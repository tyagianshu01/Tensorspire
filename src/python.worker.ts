/// <reference lib="webworker" />

import { loadPyodide, type PyodideInterface } from 'pyodide'
import type {
  RunProgress,
  RunRequest,
  RunResponse,
  SqlQueryResult,
  TestResult,
} from './runner.types'

const pyodideVersion = '314.0.8'
const indexURL = `https://cdn.jsdelivr.net/pyodide/v${pyodideVersion}/full/`
const MAX_OUTPUT_LINES = 250
const MAX_OUTPUT_CHARS = 16_000

let pyodidePromise: Promise<PyodideInterface> | undefined
let pyodideReady = false
let output: string[] = []
let outputChars = 0
let outputTruncated = false

function appendOutput(line: string) {
  if (outputTruncated) {
    return
  }
  if (output.length >= MAX_OUTPUT_LINES || outputChars + line.length > MAX_OUTPUT_CHARS) {
    outputTruncated = true
    return
  }
  output.push(line)
  outputChars += line.length
}

function getPyodide() {
  pyodidePromise ??= loadPyodide({
    indexURL,
    stdout: appendOutput,
    stderr: appendOutput,
  }).then((instance) => {
    pyodideReady = true
    return instance
  })

  return pyodidePromise
}

function postProgress(id: number, stage: string) {
  self.postMessage({
    id,
    type: 'progress',
    stage,
  } satisfies RunProgress)
}

function isInternalPyodideLine(line: string): boolean {
  return (
    line.includes('/_pyodide/') ||
    line.includes('/lib/python') ||
    line.includes('in eval_code') ||
    line.includes('in CodeRunner') ||
    line.includes('asyncio')
  )
}

function cleanPythonTraceback(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error)
  const lines = raw.replace(/\r\n/g, '\n').split('\n')

  // Drop Pyodide's internal traceback frames while keeping user frames & final exception.
  const filtered: string[] = []
  let skipNextCodeLine = false
  for (const line of lines) {
    if (/^\s*File\s+"/.test(line)) {
      if (isInternalPyodideLine(line)) {
        skipNextCodeLine = true
        continue
      }
      skipNextCodeLine = false
      filtered.push(line)
      continue
    }
    if (skipNextCodeLine) {
      skipNextCodeLine = false
      continue
    }
    if (line.trim() === 'Traceback (most recent call last):') {
      continue
    }
    filtered.push(line)
  }

  const cleaned = filtered
    .join('\n')
    .replace(/^\n+|\n+$/g, '')
    .trim()
  if (cleaned.length > 0) {
    return cleaned.split('\n').slice(-10).join('\n')
  }
  return raw.split('\n').slice(-6).join('\n')
}

function formatTestFailure(error: unknown, testCode: string): string {
  const raw = error instanceof Error ? error.message : String(error)
  const lines = raw
    .replace(/\r\n/g, '\n')
    .split('\n')
    .map((l) => l.trimEnd())
    .filter((l) => l.length > 0)

  const exceptionLine = lines[lines.length - 1] ?? 'Check failed'
  if (exceptionLine.startsWith('NotImplementedError')) {
    return 'NotImplementedError — implement your solution before checking.'
  }

  // Locate failing top-level `<exec>` line inside testCode if available.
  const testLines = testCode.trim().split('\n')
  let testLineIdx: number | null = null
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const m = /File\s+"<exec>",\s+line\s+(\d+),\s+in\s+<module>/.exec(lines[i])
    if (m) {
      const idx = Number(m[1]) - 1
      if (idx >= 0 && idx < testLines.length) {
        testLineIdx = idx
      }
      break
    }
  }

  const failingStmt = testLineIdx !== null ? testLines[testLineIdx]?.trim() : undefined

  if (exceptionLine === 'AssertionError') {
    if (failingStmt) {
      return `Output did not match expected check:\n  ${failingStmt}`
    }
    return 'Output did not match the expected check.'
  }

  if (failingStmt && !failingStmt.startsWith('assert ')) {
    return `${exceptionLine}\nWhile running: ${failingStmt}`
  }
  return exceptionLine
}

const SCRATCHPAD_RUNNER_PY = `
import ast as _ast

def _mlprob_eval_scratchpad(_code, _ns):
    _tree = _ast.parse(_code, mode="exec")
    if not _tree.body:
        return
    if isinstance(_tree.body[-1], _ast.Expr):
        _expr = _ast.Expression(_tree.body[-1].value)
        _ast.fix_missing_locations(_expr)
        _prefix = _ast.Module(body=_tree.body[:-1], type_ignores=[])
        _ast.fix_missing_locations(_prefix)
        if _prefix.body:
            exec(compile(_prefix, "<scratchpad>", "exec"), _ns)
        _val = eval(compile(_expr, "<scratchpad>", "eval"), _ns)
        if _val is not None:
            print(repr(_val))
    else:
        exec(compile(_tree, "<scratchpad>", "exec"), _ns)
`

const SQL_PREVIEW_RUNNER_PY = `
import json as _json
import sqlite3 as _sqlite3

def _mlprob_preview_sql(_fixture_sql, _query_sql):
    _db = _sqlite3.connect(":memory:")
    try:
        if _fixture_sql:
            _db.executescript(_fixture_sql)
        _cur = _db.execute(_query_sql)
        if _cur.description is None:
            return _json.dumps({"columns": [], "rows": [], "truncated": False})
        _cols = [str(d[0]) for d in _cur.description]
        _raw_rows = _cur.fetchmany(101)
        _truncated = len(_raw_rows) > 100
        _rows = []
        for _row in _raw_rows[:100]:
            _clean = []
            for _cell in _row:
                if _cell is None or isinstance(_cell, (bool, int, float, str)):
                    _clean.append(_cell)
                else:
                    _clean.append(str(_cell))
            _rows.append(_clean)
        return _json.dumps({"columns": _cols, "rows": _rows, "truncated": _truncated})
    finally:
        _db.close()
`

function isSqlQueryResult(value: unknown): value is SqlQueryResult {
  if (typeof value !== 'object' || value === null) {
    return false
  }
  const candidate = value as Record<string, unknown>
  return (
    Array.isArray(candidate.columns) &&
    Array.isArray(candidate.rows) &&
    typeof candidate.truncated === 'boolean'
  )
}

async function run(request: RunRequest): Promise<RunResponse> {
  output = []
  outputChars = 0
  outputTruncated = false

  if (!pyodideReady) {
    postProgress(request.id, 'Downloading Python runtime…')
  }
  const pyodide = await getPyodide()

  const testSource = request.tests.map((test) => test.code).join('\n')
  const importSource =
    request.language === 'python'
      ? `${request.source}\n${request.scratchpad ?? ''}\n${testSource}`
      : `import sqlite3\n${testSource}`

  if (/\b(?:numpy|pandas|scipy)\b/.test(importSource)) {
    postProgress(request.id, 'Loading scientific Python packages…')
  }
  await pyodide.loadPackagesFromImports(importSource)

  const userGlobals = pyodide.globals.get('dict')()
  const testResults: TestResult[] = []

  try {
    if (request.language === 'python') {
      postProgress(request.id, 'Executing your code…')
      await pyodide.runPythonAsync(request.source, { globals: userGlobals })
    } else {
      userGlobals.set('submitted_sql', request.source)
    }

    if (request.action === 'run') {
      if (request.language === 'sql') {
        if (request.sampleFixtureSql) {
          postProgress(request.id, 'Running query on sample database…')
          const sqlNs = pyodide.globals.get('dict')()
          try {
            sqlNs.set('_fixture_sql_arg', request.sampleFixtureSql)
            sqlNs.set('_query_sql_arg', request.source)
            await pyodide.runPythonAsync(SQL_PREVIEW_RUNNER_PY, { globals: sqlNs })
            const jsonText = String(
              await pyodide.runPythonAsync(
                '_mlprob_preview_sql(_fixture_sql_arg, _query_sql_arg)',
                { globals: sqlNs },
              ),
            )
            const parsed: unknown = JSON.parse(jsonText)
            const sqlResult = isSqlQueryResult(parsed) ? parsed : undefined
            return {
              id: request.id,
              type: 'result',
              status: 'success',
              output: output.join('\n'),
              outputTruncated,
              tests: [],
              sqlResult,
            }
          } finally {
            sqlNs.destroy()
          }
        }

        if (request.tests[0]) {
          await pyodide.runPythonAsync(request.tests[0].code, { globals: userGlobals })
        }
        return {
          id: request.id,
          type: 'result',
          status: 'success',
          output: output.join('\n') || 'Query ran against the sample dataset.',
          outputTruncated,
          tests: [],
        }
      }

      if (request.scratchpad && request.scratchpad.trim().length > 0) {
        postProgress(request.id, 'Running scratchpad…')
        const scratchGlobals = userGlobals.copy()
        try {
          scratchGlobals.set('_mlprob_scratch_code', request.scratchpad)
          await pyodide.runPythonAsync(SCRATCHPAD_RUNNER_PY, { globals: scratchGlobals })
          await pyodide.runPythonAsync(
            '_mlprob_eval_scratchpad(_mlprob_scratch_code, globals())',
            { globals: scratchGlobals },
          )
        } finally {
          scratchGlobals.destroy()
        }
      }

      return {
        id: request.id,
        type: 'result',
        status: 'success',
        output:
          output.join('\n') ||
          'Code compiled cleanly. Add a call in Scratchpad or click Check answer.',
        outputTruncated,
        tests: [],
      }
    }

    for (let index = 0; index < request.tests.length; index += 1) {
      const test = request.tests[index]
      postProgress(request.id, `Checking ${index + 1} of ${request.tests.length}…`)
      const testGlobals = userGlobals.copy()
      try {
        await pyodide.runPythonAsync(test.code, { globals: testGlobals })
        testResults.push({ name: test.name, passed: true })
      } catch (error) {
        testResults.push({
          name: test.name,
          passed: false,
          message: formatTestFailure(error, test.code),
        })
      } finally {
        testGlobals.destroy()
      }
    }

    return {
      id: request.id,
      type: 'result',
      status: 'success',
      output: output.join('\n'),
      outputTruncated,
      tests: testResults,
    }
  } finally {
    userGlobals.destroy()
  }
}

self.addEventListener('message', async (event: MessageEvent<RunRequest>) => {
  try {
    const response = await run(event.data)
    self.postMessage(response)
  } catch (error) {
    self.postMessage({
      id: event.data.id,
      type: 'result',
      status: 'error',
      output: output.join('\n'),
      outputTruncated,
      tests: [],
      error: cleanPythonTraceback(error),
    } satisfies RunResponse)
  }
})
