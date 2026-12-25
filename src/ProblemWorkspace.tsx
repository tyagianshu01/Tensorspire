import { closeBrackets } from '@codemirror/autocomplete'
import { defaultKeymap, history, historyKeymap, indentWithTab } from '@codemirror/commands'
import { python } from '@codemirror/lang-python'
import { sql, SQLite } from '@codemirror/lang-sql'
import {
  bracketMatching,
  defaultHighlightStyle,
  syntaxHighlighting,
} from '@codemirror/language'
import { Compartment, EditorState, Prec } from '@codemirror/state'
import { EditorView, keymap, lineNumbers } from '@codemirror/view'
import {
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
} from 'react'
import { TheoryDiagram } from './components/TheoryDiagram'
import { type Problem, type TableSchema, theoryByProblemId } from './problems'
import {
  readDraftLocal,
  readNoteLocal,
  writeDraftLocal,
  writeNoteLocal,
} from './progressStore'
import { cancelActiveWorkerRun, runInWorker } from './pyodideClient'
import type { RunRequest, RunResponse, SqlCellValue } from './runner.types'

type RunAction = RunRequest['action']

type LeftTab = 'description' | 'theory' | 'hints' | 'notes' | 'editorial'
type ResultsTab = 'output' | 'scratchpad'

type ProblemWorkspaceProps = {
  problem: Problem
  problemsById: ReadonlyMap<number, Problem>
  solvedIds: number[]
  arenaTopSlot?: ReactNode
  onBack: () => void
  onOpenProblem: (id: number) => void
  onToggleSolved: (id: number, solved: boolean) => void
  onNoteChange: (problemId: number, hasNote: boolean) => void
  onCheckComplete?: (stats: {
    passed: number
    total: number
    durationMs: number
    source: string
  }) => void
}

const SPLIT_COLS_KEY = 'mlprob.split.cols.v1'
const SPLIT_ROWS_KEY = 'mlprob.split.rows.v1'

const editorialEditorTheme = EditorView.theme({
  '&': {
    backgroundColor: '#ffffff',
    color: '#0f172a',
    fontSize: '13.5px',
    height: '100%',
  },
  '.cm-scroller': {
    fontFamily: 'var(--mono)',
    lineHeight: '1.6',
    overflow: 'auto',
  },
  '.cm-content': {
    padding: '14px 12px',
    caretColor: '#0f172a',
  },
  '.cm-gutters': {
    backgroundColor: '#f8fafc',
    color: '#64748b',
    borderRight: '1px solid #e2e8f0',
    fontSize: '12px',
  },
  '.cm-activeLine': {
    backgroundColor: 'rgba(15, 23, 42, 0.035)',
  },
  '.cm-activeLineGutter': {
    backgroundColor: '#f1f5f9',
    color: '#0f172a',
    fontWeight: '600',
  },
  '&.cm-focused': {
    outline: 'none',
  },
  '.cm-selectionBackground, ::selection': {
    backgroundColor: 'rgba(5, 150, 105, 0.14)',
  },
})

function clampPercent(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value))
}

function readStoredPercent(key: string, fallback: number, min: number, max: number) {
  try {
    const raw = window.localStorage.getItem(key)
    if (!raw) return fallback
    const parsed = Number(raw)
    return Number.isFinite(parsed) ? clampPercent(parsed, min, max) : fallback
  } catch {
    return fallback
  }
}

function writeStoredPercent(key: string, value: number) {
  try {
    window.localStorage.setItem(key, String(Math.round(value * 10) / 10))
  } catch {
    // Ignore storage quota or private-mode errors cleanly.
  }
}

function formatSqlCell(value: SqlCellValue) {
  if (value === null) {
    return <span className="sql-null">NULL</span>
  }
  if (typeof value === 'boolean') {
    return value ? 'true' : 'false'
  }
  return String(value)
}

function renderInlineCode(text: string) {
  const parts = text.split(/(`[^`]+`)/g)
  return parts.map((part, idx) => {
    if (part.startsWith('`') && part.endsWith('`') && part.length >= 2) {
      return (
        <code key={idx} className="inline-code">
          {part.slice(1, -1)}
        </code>
      )
    }
    return part
  })
}

function splitTopLevelArgs(expr: string): string[] {
  const parts: string[] = []
  let depth = 0
  let quote: string | null = null
  let start = 0
  for (let i = 0; i < expr.length; i += 1) {
    const ch = expr[i]
    if (quote) {
      if (ch === '\\') {
        i += 1
        continue
      }
      if (ch === quote) quote = null
      continue
    }
    if (ch === '"' || ch === "'") {
      quote = ch
      continue
    }
    if (ch === '(' || ch === '[' || ch === '{') depth += 1
    else if (ch === ')' || ch === ']' || ch === '}') depth -= 1
    else if (ch === ',' && depth === 0) {
      parts.push(expr.slice(start, i).trim())
      start = i + 1
    }
  }
  const tail = expr.slice(start).trim()
  if (tail.length > 0) parts.push(tail)
  return parts
}

function findTopLevelEquals(expr: string): number {
  let depth = 0
  let quote: string | null = null
  for (let i = 0; i < expr.length - 1; i += 1) {
    const ch = expr[i]
    if (quote) {
      if (ch === '\\') {
        i += 1
        continue
      }
      if (ch === quote) quote = null
      continue
    }
    if (ch === '"' || ch === "'") {
      quote = ch
      continue
    }
    if (ch === '(' || ch === '[' || ch === '{') depth += 1
    else if (ch === ')' || ch === ']' || ch === '}') depth -= 1
    else if (depth === 0 && ch === '=' && expr[i + 1] === '=' && expr[i - 1] !== '!' && expr[i - 1] !== '<' && expr[i - 1] !== '>') {
      return i
    }
  }
  return -1
}

function hasBalancedBrackets(expr: string): boolean {
  let depth = 0
  let quote: string | null = null
  for (let i = 0; i < expr.length; i += 1) {
    const ch = expr[i]
    if (quote) {
      if (ch === '\\') {
        i += 1
        continue
      }
      if (ch === quote) quote = null
      continue
    }
    if (ch === '"' || ch === "'") {
      quote = ch
      continue
    }
    if (ch === '(' || ch === '[' || ch === '{') depth += 1
    else if (ch === ')' || ch === ']' || ch === '}') depth -= 1
    if (depth < 0) return false
  }
  return depth === 0 && quote === null
}

function buildScratchpadFromTest(testNumber: number, testName: string, testCode: string): string {
  const lines = testCode.trim().split('\n')
  const header = [
    `# Failed check #${testNumber}: ${testName}`,
    '# Inspect or modify inputs below, then click Run scratchpad.',
  ]
  const hasCompoundFlow = lines.some((line) => /^(try|except|for|while|if)\b/.test(line.trim()))
  if (hasCompoundFlow) {
    return [...header, ...lines].join('\n')
  }

  const outLines: string[] = [...header]
  for (const line of lines) {
    const trimmed = line.trim()
    if (!trimmed.startsWith('assert ') || line !== trimmed || !hasBalancedBrackets(trimmed)) {
      outLines.push(line)
      continue
    }
    const cond = trimmed.slice('assert '.length).trim()
    const eqPos = findTopLevelEquals(cond)
    if (eqPos > 0) {
      const lhs = cond.slice(0, eqPos).trim()
      const rhs = cond.slice(eqPos + 2).trim()
      outLines.push(`_got = ${lhs}`)
      outLines.push('print("Actual:", repr(_got))')
      outLines.push(`print("Expected:", repr(${rhs}))`)
      continue
    }
    const closeMatch = /^(?:np\.allclose|np\.array_equal)\(([\s\S]+)\)$/.exec(cond)
    if (closeMatch) {
      const args = splitTopLevelArgs(closeMatch[1])
      if (args.length >= 2) {
        outLines.push(`_got = ${args[0]}`)
        outLines.push('print("Actual:", repr(_got))')
        outLines.push(`print("Expected:", repr(${args[1]}))`)
        continue
      }
    }
    outLines.push(`print("Check passed:", bool(${cond}))`)
  }
  return outLines.join('\n')
}

function extractSqlFixtureFromTest(testCode: string): string | null {
  const tripleMatch = /executescript\(\s*(?:"""([\s\S]*?)"""|'''([\s\S]*?)''')\s*\)/.exec(testCode)
  if (tripleMatch) {
    return (tripleMatch[1] ?? tripleMatch[2] ?? '').trim()
  }
  const singleMatch = /executescript\(\s*(?:"([^"]*)"|'([^']*)')\s*\)/.exec(testCode)
  if (singleMatch) {
    return (singleMatch[1] ?? singleMatch[2] ?? '').trim()
  }
  return null
}

function SchemaCard({ schema }: { schema: TableSchema }) {
  return (
    <div className="schema-card">
      <div className="schema-card-head">
        <code className="schema-table-name">{schema.name}</code>
        <div className="schema-columns">
          {schema.columns.map((col) => (
            <span key={col.name} className="schema-col-chip">
              <code>{col.name}</code>
              <span className="schema-col-type">{col.type}</span>
            </span>
          ))}
        </div>
      </div>

      {schema.sampleRows && schema.sampleRows.length > 0 && (
        <div className="schema-table-wrap">
          <table className="data-mini-table">
            <thead>
              <tr>
                {schema.columns.map((col) => (
                  <th key={col.name}>{col.name}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {schema.sampleRows.map((row, rowIndex) => (
                <tr key={rowIndex}>
                  {row.map((cell, cellIndex) => (
                    <td key={cellIndex}>{formatSqlCell(cell)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

export function ProblemWorkspace({
  problem,
  problemsById,
  solvedIds,
  arenaTopSlot,
  onBack,
  onOpenProblem,
  onToggleSolved,
  onNoteChange,
  onCheckComplete,
}: ProblemWorkspaceProps) {
  const [code, setCode] = useState<string>(() => readDraftLocal(problem.id, problem.starterCode))
  const [scratchpad, setScratchpad] = useState<string>(() => problem.runSnippet ?? '')
  const [notes, setNotes] = useState<string>(() => readNoteLocal(problem.id))
  const [leftTab, setLeftTab] = useState<LeftTab>('description')
  const [resultsTab, setResultsTab] = useState<ResultsTab>('output')
  const [revealedHintsCount, setRevealedHintsCount] = useState<number>(0)
  const [editorialRevealed, setEditorialRevealed] = useState<boolean>(false)
  const [copiedSolution, setCopiedSolution] = useState<boolean>(false)
  const [confirmReset, setConfirmReset] = useState<boolean>(false)
  const [runningAction, setRunningAction] = useState<RunAction | null>(null)
  const [progressStage, setProgressStage] = useState<string>('')
  const [response, setResponse] = useState<RunResponse | null>(null)
  const [lastAction, setLastAction] = useState<RunAction | null>(null)

  const [leftPercent, setLeftPercent] = useState<number>(() =>
    readStoredPercent(SPLIT_COLS_KEY, 44, 28, 64),
  )
  const [editorPercent, setEditorPercent] = useState<number>(() =>
    readStoredPercent(SPLIT_ROWS_KEY, 60, 28, 76),
  )

  const workspaceGridRef = useRef<HTMLDivElement | null>(null)
  const codingColumnRef = useRef<HTMLDivElement | null>(null)
  const editorHostRef = useRef<HTMLDivElement | null>(null)
  const editorViewRef = useRef<EditorView | null>(null)
  const languageCompartmentRef = useRef<Compartment>(new Compartment())
  const mountedRunRef = useRef<(action: RunAction) => void>(() => {})
  const onCheckCompleteRef = useRef(onCheckComplete)

  useEffect(() => {
    onCheckCompleteRef.current = onCheckComplete
  }, [onCheckComplete])

  const isSolved = solvedIds.includes(problem.id)
  const isDirty = code !== problem.starterCode
  const theory = theoryByProblemId[problem.id]
  const passedCount = response?.tests.filter((t) => t.passed).length ?? 0
  const totalTests = response?.tests.length ?? 0
  const allPassed = totalTests > 0 && passedCount === totalTests
  const firstFailedIndex = response?.tests.findIndex((t) => !t.passed) ?? -1
  const firstFailedTest = firstFailedIndex >= 0 ? response?.tests[firstFailedIndex] : undefined
  const failingProblemTest = firstFailedIndex >= 0 ? problem.tests[firstFailedIndex] : undefined
  const failingSqlFixture =
    problem.language === 'sql' && failingProblemTest
      ? extractSqlFixtureFromTest(failingProblemTest.code)
      : null

  const execute = useCallback(
    async (action: RunAction, fixtureOverrideSql?: string) => {
      const currentCode = editorViewRef.current?.state.doc.toString() ?? code
      setRunningAction(action)
      setLastAction(action)
      setResultsTab('output')
      setProgressStage(
        action === 'run' ? 'Preparing sample execution…' : 'Preparing test suite…',
      )

      const startedAt = performance.now()
      try {
        const result = await runInWorker(
          {
            action,
            language: problem.language,
            source: currentCode,
            tests: problem.tests,
            sampleFixtureSql: fixtureOverrideSql ?? problem.sampleFixtureSql,
            scratchpad: problem.language === 'python' ? scratchpad : undefined,
          },
          (stage) => setProgressStage(stage),
        )
        const durationMs = Math.max(1, Math.round(performance.now() - startedAt))
        setResponse(result)
        setRunningAction(null)
        setProgressStage('')

        if (action === 'check' && result.status === 'success' && result.tests.length > 0) {
          const passed = result.tests.filter((t) => t.passed).length
          onCheckCompleteRef.current?.({
            passed,
            total: result.tests.length,
            durationMs,
            source: currentCode,
          })
          if (passed === result.tests.length && !solvedIds.includes(problem.id)) {
            onToggleSolved(problem.id, true)
          }
        }
      } catch (error) {
        setRunningAction(null)
        setProgressStage('')
        if (error instanceof Error && error.message === 'Run cancelled') {
          setResponse({
            id: 0,
            type: 'result',
            status: 'error',
            output: '',
            tests: [],
            error: 'Execution stopped by user.',
          })
          return
        }
        setResponse({
          id: 0,
          type: 'result',
          status: 'error',
          output: '',
          tests: [],
          error: error instanceof Error ? error.message : String(error),
        })
      }
    },
    [code, onToggleSolved, problem, scratchpad, solvedIds],
  )

  useEffect(() => {
    mountedRunRef.current = (action: RunAction) => {
      void execute(action)
    }
  }, [execute])

  useEffect(() => {
    const host = editorHostRef.current
    if (!host) return

    const langExtension =
      problem.language === 'sql' ? sql({ dialect: SQLite }) : python()

    const state = EditorState.create({
      doc: readDraftLocal(problem.id, problem.starterCode),
      extensions: [
        lineNumbers(),
        history(),
        bracketMatching(),
        closeBrackets(),
        syntaxHighlighting(defaultHighlightStyle, { fallback: true }),
        languageCompartmentRef.current.of(langExtension),
        editorialEditorTheme,
        Prec.highest(
          keymap.of([
            {
              key: 'Mod-Enter',
              run: () => {
                mountedRunRef.current('check')
                return true
              },
            },
            {
              key: 'Shift-Enter',
              run: () => {
                mountedRunRef.current('run')
                return true
              },
            },
          ]),
        ),
        keymap.of([indentWithTab, ...defaultKeymap, ...historyKeymap]),
        EditorView.updateListener.of((update) => {
          if (update.docChanged) {
            const nextCode = update.state.doc.toString()
            setCode(nextCode)
            writeDraftLocal(problem.id, nextCode)
          }
        }),
      ],
    })

    const view = new EditorView({ state, parent: host })
    editorViewRef.current = view

    return () => {
      view.destroy()
      editorViewRef.current = null
      cancelActiveWorkerRun()
    }
    // ProblemWorkspace is keyed by problem.id from App.tsx.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [problem.id])

  const handleStop = () => {
    cancelActiveWorkerRun()
    setRunningAction(null)
    setProgressStage('')
  }

  const handleLoadFailingToScratchpad = () => {
    if (!failingProblemTest || firstFailedIndex < 0) return
    const nextSnippet = buildScratchpadFromTest(
      firstFailedIndex + 1,
      failingProblemTest.name,
      failingProblemTest.code,
    )
    setScratchpad(nextSnippet)
    setResultsTab('scratchpad')
  }

  const handleConfirmReset = () => {
    const starter = problem.starterCode
    const view = editorViewRef.current
    if (view) {
      view.dispatch({
        changes: { from: 0, to: view.state.doc.length, insert: starter },
      })
    }
    setCode(starter)
    writeDraftLocal(problem.id, starter)
    setConfirmReset(false)
    setResponse(null)
  }

  const handleNotesUpdate = (nextValue: string) => {
    setNotes(nextValue)
    writeNoteLocal(problem.id, nextValue)
    onNoteChange(problem.id, nextValue.trim().length > 0)
  }

  const handleCopySolution = async () => {
    try {
      await navigator.clipboard.writeText(problem.referenceSolution)
      setCopiedSolution(true)
      window.setTimeout(() => setCopiedSolution(false), 1800)
    } catch {
      // Clipboard API unavailable; ignore gracefully.
    }
  }

  const startColumnDrag = (event: ReactPointerEvent<HTMLDivElement>) => {
    const container = workspaceGridRef.current
    if (!container) return
    event.preventDefault()

    const handleMove = (moveEvent: PointerEvent) => {
      const rect = container.getBoundingClientRect()
      if (rect.width <= 0) return
      const pct = clampPercent(
        ((moveEvent.clientX - rect.left) / rect.width) * 100,
        28,
        64,
      )
      setLeftPercent(pct)
      writeStoredPercent(SPLIT_COLS_KEY, pct)
    }

    const handleUp = () => {
      window.removeEventListener('pointermove', handleMove)
      window.removeEventListener('pointerup', handleUp)
    }

    window.addEventListener('pointermove', handleMove)
    window.addEventListener('pointerup', handleUp)
  }

  const startRowDrag = (event: ReactPointerEvent<HTMLDivElement>) => {
    const container = codingColumnRef.current
    if (!container) return
    event.preventDefault()

    const handleMove = (moveEvent: PointerEvent) => {
      const rect = container.getBoundingClientRect()
      if (rect.height <= 0) return
      const pct = clampPercent(
        ((moveEvent.clientY - rect.top) / rect.height) * 100,
        28,
        76,
      )
      setEditorPercent(pct)
      writeStoredPercent(SPLIT_ROWS_KEY, pct)
    }

    const handleUp = () => {
      window.removeEventListener('pointermove', handleMove)
      window.removeEventListener('pointerup', handleUp)
    }

    window.addEventListener('pointermove', handleMove)
    window.addEventListener('pointerup', handleUp)
  }

  const handleColumnKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowLeft') {
      event.preventDefault()
      setLeftPercent((prev) => {
        const next = clampPercent(prev - 3, 28, 64)
        writeStoredPercent(SPLIT_COLS_KEY, next)
        return next
      })
    } else if (event.key === 'ArrowRight') {
      event.preventDefault()
      setLeftPercent((prev) => {
        const next = clampPercent(prev + 3, 28, 64)
        writeStoredPercent(SPLIT_COLS_KEY, next)
        return next
      })
    }
  }

  const handleRowKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowUp') {
      event.preventDefault()
      setEditorPercent((prev) => {
        const next = clampPercent(prev - 4, 28, 76)
        writeStoredPercent(SPLIT_ROWS_KEY, next)
        return next
      })
    } else if (event.key === 'ArrowDown') {
      event.preventDefault()
      setEditorPercent((prev) => {
        const next = clampPercent(prev + 4, 28, 76)
        writeStoredPercent(SPLIT_ROWS_KEY, next)
        return next
      })
    }
  }

  return (
    <div className="workspace-shell">
      {arenaTopSlot}
      <header className="workspace-topbar">
        <div className="workspace-topbar-left">
          <button type="button" className="btn-ghost" onClick={onBack}>
            &larr; {arenaTopSlot ? 'Arena' : 'Library'}
          </button>
          <span className="topbar-divider" aria-hidden="true" />
          <div className="workspace-title-group">
            <span className="problem-id-chip">#{problem.id}</span>
            <h1 className="workspace-problem-title">{problem.title}</h1>
          </div>
        </div>

        <div className="workspace-topbar-actions">
          <span className={`diff-pill diff-${problem.difficulty.toLowerCase()}`}>
            {problem.difficulty}
          </span>
          <span className="meta-chip">{problem.topic}</span>
          <span className="meta-chip">{problem.language === 'sql' ? 'SQL' : 'Python'}</span>
          <span className="meta-chip">{problem.time}</span>

          <button
            type="button"
            className={`btn-solved ${isSolved ? 'is-solved' : ''}`}
            onClick={() => onToggleSolved(problem.id, !isSolved)}
          >
            {isSolved ? '✓ Solved' : 'Mark solved'}
          </button>
        </div>
      </header>

      <div
        ref={workspaceGridRef}
        className="workspace-split"
        style={{ '--split-left': `${leftPercent}%` } as CSSProperties}
      >
        <section className="workspace-pane workspace-left-pane" aria-label="Problem study panel">
          <nav className="pane-tabs" aria-label="Problem sections">
            <button
              type="button"
              className={`pane-tab ${leftTab === 'description' ? 'is-active' : ''}`}
              onClick={() => setLeftTab('description')}
            >
              Description
            </button>
            <button
              type="button"
              className={`pane-tab ${leftTab === 'theory' ? 'is-active' : ''}`}
              onClick={() => setLeftTab('theory')}
            >
              Theory
            </button>
            <button
              type="button"
              className={`pane-tab ${leftTab === 'hints' ? 'is-active' : ''}`}
              onClick={() => setLeftTab('hints')}
            >
              Hints ({problem.hints.length})
            </button>
            <button
              type="button"
              className={`pane-tab ${leftTab === 'notes' ? 'is-active' : ''}`}
              onClick={() => setLeftTab('notes')}
            >
              Notes{notes.trim().length > 0 ? ' •' : ''}
            </button>
            <button
              type="button"
              className={`pane-tab ${leftTab === 'editorial' ? 'is-active' : ''}`}
              onClick={() => setLeftTab('editorial')}
            >
              Editorial
            </button>
          </nav>

          <div className="pane-scroll-body">
            {leftTab === 'description' && (
              <div className="statement-stack">
                <p className="learning-goal-callout">{problem.learningGoal}</p>

                {problem.prerequisites.length > 0 && (
                  <div className="prereq-row">
                    <span className="section-label">Prerequisites</span>
                    <div className="prereq-list">
                      {problem.prerequisites.map((preId) => {
                        const pre = problemsById.get(preId)
                        const preSolved = solvedIds.includes(preId)
                        if (!pre) return null
                        return (
                          <button
                            key={preId}
                            type="button"
                            className={`prereq-chip ${preSolved ? 'is-done' : ''}`}
                            onClick={() => onOpenProblem(preId)}
                          >
                            {preSolved ? '✓ ' : ''}#{pre.id} {pre.title}
                          </button>
                        )
                      })}
                    </div>
                  </div>
                )}

                <div className="statement-section">
                  <h2>Problem</h2>
                  <div className="prompt-paragraphs">
                    {problem.prompt.split('\n\n').map((paragraph, idx) => (
                      <p key={idx} className="prompt-prose">
                        {renderInlineCode(paragraph)}
                      </p>
                    ))}
                  </div>
                </div>

                <div className="statement-section">
                  <h3>Signature</h3>
                  <div className="code-callout">
                    <code>{problem.signature}</code>
                  </div>
                </div>

                <div className="statement-section">
                  <h3>Example</h3>
                  <pre className="example-block">
                    <code>{problem.example}</code>
                  </pre>
                </div>

                <div className="statement-section">
                  <h3>Constraints</h3>
                  <ul className="clean-list">
                    {problem.constraints.map((item) => (
                      <li key={item}>{renderInlineCode(item)}</li>
                    ))}
                  </ul>
                </div>

                {problem.schemas && problem.schemas.length > 0 && (
                  <div className="statement-section">
                    <h3>Tables & Sample Fixture</h3>
                    <div className="schemas-stack">
                      {problem.schemas.map((schema) => (
                        <SchemaCard key={schema.name} schema={schema} />
                      ))}
                    </div>
                  </div>
                )}

                <div className="tag-strip">
                  {problem.tags.map((tag) => (
                    <span key={tag} className="topic-tag">
                      {tag}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {leftTab === 'theory' && theory && (
              <div className="statement-stack">
                <TheoryDiagram kind={theory.diagram} caption={theory.diagramCaption} />

                <div className="statement-section">
                  <h2>Where It Is Required</h2>
                  <p className="prompt-prose">{renderInlineCode(theory.whereUsed)}</p>
                </div>

                <div className="statement-section">
                  <h3>Why It Matters in Practice</h3>
                  <p className="theory-callout">{renderInlineCode(theory.whyItMatters)}</p>
                </div>

                <div className="statement-section">
                  <h3>Mathematical Intuition</h3>
                  <div className="prompt-paragraphs">
                    {theory.mathIntuition.map((para, idx) => (
                      <p key={idx} className="prompt-prose">
                        {renderInlineCode(para)}
                      </p>
                    ))}
                  </div>
                </div>

                <div className="statement-section">
                  <h3>Key Equations &amp; Invariants</h3>
                  <ul className="formula-list">
                    {theory.keyFormulas.map((formula, idx) => (
                      <li key={idx} className="formula-item">
                        <code>{formula}</code>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            )}

            {leftTab === 'hints' && (
              <div className="statement-stack">
                <p className="section-note">
                  Reveal hints one at a time if you get stuck before opening the reference solution.
                </p>

                {revealedHintsCount > 0 && (
                  <ol className="hint-list">
                    {problem.hints.slice(0, revealedHintsCount).map((hint, idx) => (
                      <li key={idx} className="hint-card">
                        <span className="hint-index">Hint {idx + 1}</span>
                        <p>{hint}</p>
                      </li>
                    ))}
                  </ol>
                )}

                {revealedHintsCount < problem.hints.length ? (
                  <div className="hint-controls">
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => setRevealedHintsCount((prev) => prev + 1)}
                    >
                      Reveal hint {revealedHintsCount + 1} of {problem.hints.length}
                    </button>
                  </div>
                ) : (
                  <p className="section-note">All {problem.hints.length} hints revealed.</p>
                )}
              </div>
            )}

            {leftTab === 'notes' && (
              <div className="statement-stack notes-pane">
                <div className="notes-header">
                  <div>
                    <h2>Personal study notes</h2>
                    <p className="section-note">
                      Saved locally in your browser per problem. Not shared with code drafts.
                    </p>
                  </div>
                  {notes.trim().length > 0 && (
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={() => handleNotesUpdate('')}
                    >
                      Clear notes
                    </button>
                  )}
                </div>

                <textarea
                  className="notes-textarea"
                  value={notes}
                  onChange={(e) => handleNotesUpdate(e.target.value)}
                  placeholder="Write intuition, edge cases to remember, or why your earlier attempt failed…"
                  aria-label="Personal study notes"
                />

                <div className="notes-footer">
                  <span>{notes.length} characters</span>
                  <span>Stored locally as mlprob.note.v1.{problem.id}</span>
                </div>
              </div>
            )}

            {leftTab === 'editorial' && (
              <div className="statement-stack">
                {!editorialRevealed ? (
                  <div className="editorial-gate">
                    <h2>Reference Solution &amp; Editorial</h2>
                    <p className="section-note">
                      Work through the implementation or run checks first. When ready, reveal the
                      editorial walkthrough, complexity notes, common bugs, and verified solution.
                    </p>
                    <button
                      type="button"
                      className="btn-primary"
                      onClick={() => setEditorialRevealed(true)}
                    >
                      Reveal solution &amp; explanation
                    </button>
                  </div>
                ) : (
                  <div className="editorial-revealed">
                    <div className="editorial-head">
                      <h2>Editorial Walkthrough</h2>
                      <button
                        type="button"
                        className="btn-ghost"
                        onClick={() => setEditorialRevealed(false)}
                      >
                        Hide editorial
                      </button>
                    </div>

                    <div className="statement-section">
                      <h3>Approach</h3>
                      <p className="prompt-prose">{problem.explanation}</p>
                    </div>

                    <div className="statement-section">
                      <h3>Complexity</h3>
                      <p className="code-callout">
                        <code>{problem.complexity}</code>
                      </p>
                    </div>

                    <div className="statement-section">
                      <h3>Common Pitfalls</h3>
                      <ul className="clean-list">
                        {problem.commonMistakes.map((mistake) => (
                          <li key={mistake}>{mistake}</li>
                        ))}
                      </ul>
                    </div>

                    <div className="statement-section">
                      <div className="editorial-code-head">
                        <h3>Verified Reference Solution</h3>
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={handleCopySolution}
                        >
                          {copiedSolution ? 'Copied' : 'Copy solution'}
                        </button>
                      </div>
                      <pre className="code-block">
                        <code>{problem.referenceSolution.trimEnd()}</code>
                      </pre>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        <div
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize description and editor panels"
          aria-valuenow={Math.round(leftPercent)}
          aria-valuemin={28}
          aria-valuemax={64}
          tabIndex={0}
          className="splitter splitter-vertical"
          onPointerDown={startColumnDrag}
          onKeyDown={handleColumnKeyDown}
        />

        <div
          ref={codingColumnRef}
          className="workspace-pane workspace-right-pane"
          style={{ '--split-editor': `${editorPercent}%` } as CSSProperties}
        >
          <section className="editor-card" aria-label="Code editor">
            <div className="editor-toolbar">
              <div className="editor-toolbar-left">
                <span className="editor-label">
                  {problem.language === 'sql' ? 'SQLite Query' : 'Python 3 + NumPy / Pandas'}
                </span>
                {isDirty && <span className="dirty-indicator">Modified</span>}
              </div>

              <div className="editor-toolbar-actions">
                {!confirmReset ? (
                  <button
                    type="button"
                    className="btn-ghost"
                    disabled={!isDirty}
                    onClick={() => setConfirmReset(true)}
                  >
                    Reset code
                  </button>
                ) : (
                  <span className="confirm-reset-group">
                    <button
                      type="button"
                      className="btn-danger-inline"
                      onClick={handleConfirmReset}
                    >
                      Confirm reset
                    </button>
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={() => setConfirmReset(false)}
                    >
                      Cancel
                    </button>
                  </span>
                )}

                {runningAction ? (
                  <button type="button" className="btn-stop" onClick={handleStop}>
                    Stop
                  </button>
                ) : (
                  <>
                    <button
                      type="button"
                      className="btn-secondary"
                      title="Run sample / scratchpad (Shift+Enter)"
                      onClick={() => void execute('run')}
                    >
                      Run
                    </button>
                    <button
                      type="button"
                      className="btn-primary"
                      title="Run full test suite (Ctrl/Cmd+Enter)"
                      onClick={() => void execute('check')}
                    >
                      Check answer
                    </button>
                  </>
                )}
              </div>
            </div>

            <div ref={editorHostRef} className="editor-host" />
          </section>

          <div
            role="separator"
            aria-orientation="horizontal"
            aria-label="Resize code editor and results panel"
            aria-valuenow={Math.round(editorPercent)}
            aria-valuemin={28}
            aria-valuemax={76}
            tabIndex={0}
            className="splitter splitter-horizontal"
            onPointerDown={startRowDrag}
            onKeyDown={handleRowKeyDown}
          />

          <section className="results-card" aria-label="Execution results">
            <div className="results-head">
              <div className="results-tabs">
                <button
                  type="button"
                  className={`pane-tab ${resultsTab === 'output' ? 'is-active' : ''}`}
                  onClick={() => setResultsTab('output')}
                >
                  Output
                  {response && lastAction === 'check' && totalTests > 0 && (
                    <span className={`result-count-pill ${allPassed ? 'is-pass' : 'is-fail'}`}>
                      {passedCount}/{totalTests}
                    </span>
                  )}
                </button>

                {problem.language === 'python' && (
                  <button
                    type="button"
                    className={`pane-tab ${resultsTab === 'scratchpad' ? 'is-active' : ''}`}
                    onClick={() => setResultsTab('scratchpad')}
                  >
                    Scratchpad
                  </button>
                )}
              </div>

              <span className="shortcut-hint">
                Run: <kbd>Shift+Enter</kbd> &middot; Check: <kbd>Ctrl+Enter</kbd>
              </span>
            </div>

            <div className="results-scroll-body" aria-live="polite">
              {resultsTab === 'scratchpad' && problem.language === 'python' ? (
                <div className="scratchpad-pane">
                  <p className="section-note">
                    Run arbitrary Python statements or a quick function call against your code above
                    when clicking <strong>Run</strong>. The final expression is printed automatically.
                  </p>
                  <textarea
                    className="scratchpad-textarea"
                    value={scratchpad}
                    onChange={(e) => setScratchpad(e.target.value)}
                    placeholder="e.g. my_func([1, 2, 3])"
                    spellCheck={false}
                    aria-label="Python scratchpad"
                  />
                  <div className="scratchpad-actions">
                    <button
                      type="button"
                      className="btn-secondary"
                      disabled={runningAction !== null}
                      onClick={() => void execute('run')}
                    >
                      Run scratchpad
                    </button>
                    {problem.runSnippet && scratchpad !== problem.runSnippet && (
                      <button
                        type="button"
                        className="btn-ghost"
                        onClick={() => setScratchpad(problem.runSnippet ?? '')}
                      >
                        Restore sample snippet
                      </button>
                    )}
                  </div>
                </div>
              ) : (
                <div className="output-pane">
                  {runningAction && (
                    <div className="status-banner is-running">
                      <span className="spinner-dot" aria-hidden="true" />
                      <span>{progressStage || 'Running…'}</span>
                    </div>
                  )}

                  {!runningAction && !response && (
                    <div className="empty-results-hint">
                      {problem.language === 'sql'
                        ? 'Click Run to preview query results on the sample tables, or Check answer to verify against all grading databases.'
                        : 'Click Run to execute your code with the Scratchpad snippet, or Check answer to run the test suite.'}
                    </div>
                  )}

                  {!runningAction && response && (
                    <>
                      {response.status === 'error' && response.error && (
                        <div className="status-banner is-error">
                          <strong>Execution error</strong>
                          <pre className="error-pre">{response.error}</pre>
                        </div>
                      )}

                      {response.sqlResult && (
                        <div className="sql-result-block">
                          <div className="sql-result-meta">
                            <span>
                              Sample database query returned {response.sqlResult.rows.length} row
                              {response.sqlResult.rows.length === 1 ? '' : 's'}
                              {response.sqlResult.truncated ? ' (capped at 100 rows)' : ''}
                            </span>
                          </div>
                          {response.sqlResult.columns.length > 0 ? (
                            <div className="schema-table-wrap">
                              <table className="data-mini-table is-result">
                                <thead>
                                  <tr>
                                    {response.sqlResult.columns.map((col, idx) => (
                                      <th key={`${col}-${idx}`}>{col}</th>
                                    ))}
                                  </tr>
                                </thead>
                                <tbody>
                                  {response.sqlResult.rows.length === 0 ? (
                                    <tr>
                                      <td
                                        colSpan={response.sqlResult.columns.length}
                                        className="sql-empty-row"
                                      >
                                        Query returned 0 rows.
                                      </td>
                                    </tr>
                                  ) : (
                                    response.sqlResult.rows.map((row, rIdx) => (
                                      <tr key={rIdx}>
                                        {row.map((cell, cIdx) => (
                                          <td key={cIdx}>{formatSqlCell(cell)}</td>
                                        ))}
                                      </tr>
                                    ))
                                  )}
                                </tbody>
                              </table>
                            </div>
                          ) : (
                            <p className="section-note">Query returned no result columns.</p>
                          )}
                        </div>
                      )}

                      {response.output && (
                        <div className="stdout-block">
                          <div className="stdout-label">Console output</div>
                          <pre className="stdout-pre">{response.output}</pre>
                          {response.outputTruncated && (
                            <p className="truncation-note">
                              Output truncated at 250 lines / 16 KB.
                            </p>
                          )}
                        </div>
                      )}

                      {response.tests.length > 0 && (
                        <div className="check-summary">
                          <div className={`status-banner ${allPassed ? 'is-pass' : 'is-fail'}`}>
                            <strong>
                              {allPassed
                                ? `Accepted — all ${totalTests} hidden checks passed`
                                : `${passedCount} of ${totalTests} hidden checks passed`}
                            </strong>
                          </div>

                          {!allPassed && firstFailedTest && (
                            <div className="test-result-item is-fail">
                              <div className="test-result-head">
                                <div className="test-result-row">
                                  <span className="test-result-icon" aria-hidden="true">
                                    ✗
                                  </span>
                                  <span className="test-result-name">
                                    Failed at check #{firstFailedIndex + 1}: {firstFailedTest.name}
                                  </span>
                                </div>
                                {problem.language === 'python' && failingProblemTest && (
                                  <button
                                    type="button"
                                    className="btn-secondary test-debug-btn"
                                    onClick={handleLoadFailingToScratchpad}
                                  >
                                    Debug in Scratchpad &rarr;
                                  </button>
                                )}
                                {problem.language === 'sql' && failingSqlFixture && (
                                  <button
                                    type="button"
                                    className="btn-secondary test-debug-btn"
                                    onClick={() => void execute('run', failingSqlFixture)}
                                  >
                                    Run on failing tables &rarr;
                                  </button>
                                )}
                              </div>
                              {firstFailedTest.message && (
                                <pre className="error-pre test-failure-pre">
                                  {firstFailedTest.message}
                                </pre>
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  )
}
