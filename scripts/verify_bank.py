import json
import sqlite3
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LOAD_CATALOG_JS = r"""
import { rolldown } from 'rolldown'
import path from 'node:path'

const bundle = await rolldown({
  input: path.resolve(process.cwd(), 'src/problems.ts'),
})
const { output } = await bundle.generate({ format: 'esm' })
await bundle.close()
const code = output[0].code
const mod = await import(
  'data:text/javascript;base64,' + Buffer.from(code, 'utf8').toString('base64')
)
process.stdout.write(
  JSON.stringify({
    problems: mod.problems,
    learningTracks: mod.learningTracks,
    theoryByProblemId: mod.theoryByProblemId,
  }),
)
"""

REQUIRED_NON_EMPTY_STRINGS = (
    'title',
    'topic',
    'difficulty',
    'time',
    'language',
    'status',
    'learningGoal',
    'prompt',
    'signature',
    'example',
    'starterCode',
    'referenceSolution',
    'explanation',
    'complexity',
)


def load_catalog() -> dict:
    proc = subprocess.run(
        ['node', '--input-type=module', '-e', LOAD_CATALOG_JS],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding='utf-8',
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f'Failed to bundle src/problems.ts:\n{proc.stderr}')
    return json.loads(proc.stdout)


def validate_metadata(problems: list[dict], tracks: list[dict], theory_map: dict[str, dict]) -> list[str]:
    errors: list[str] = []
    by_id: dict[int, dict] = {}

    for p in problems:
        pid = p.get('id')
        if not isinstance(pid, int):
            errors.append(f'Problem has invalid id: {pid!r}')
            continue
        if pid in by_id:
            errors.append(f'Duplicate problem id: #{pid}')
            continue
        by_id[pid] = p

        for field in REQUIRED_NON_EMPTY_STRINGS:
            val = p.get(field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f'#{pid}: empty or invalid {field}')

        for list_field in ('tags', 'constraints', 'commonMistakes', 'tests', 'hints'):
            val = p.get(list_field)
            if not isinstance(val, list) or len(val) == 0:
                errors.append(f'#{pid}: {list_field} must be a non-empty list')

        if p.get('language') == 'sql':
            if not p.get('schemas'):
                errors.append(f'#{pid}: SQL problem missing schemas')
            if not p.get('sampleFixtureSql'):
                errors.append(f'#{pid}: SQL problem missing sampleFixtureSql')

        seen_test_names: set[str] = set()
        for t in p.get('tests', []):
            name = t.get('name', '').strip()
            if not name:
                errors.append(f'#{pid}: test missing name')
            elif name in seen_test_names:
                errors.append(f'#{pid}: duplicate test name {name!r}')
            seen_test_names.add(name)

    for pid, p in by_id.items():
        for pre in p.get('prerequisites', []):
            if pre not in by_id:
                errors.append(f'#{pid}: prerequisite #{pre} does not exist in catalog')
            elif pre == pid:
                errors.append(f'#{pid}: problem cannot depend on itself')

    seen_track_ids: set[str] = set()
    covered_ids: set[int] = set()
    for track in tracks:
        tid = track.get('id', '')
        if not tid or tid in seen_track_ids:
            errors.append(f'Invalid or duplicate track id: {tid!r}')
        seen_track_ids.add(tid)
        for pid in track.get('problemIds', []):
            if pid not in by_id:
                errors.append(f'Track {tid!r} references missing problem #{pid}')
            elif pid in covered_ids:
                errors.append(f'Problem #{pid} appears in multiple tracks')
            covered_ids.add(pid)

    missing_from_tracks = sorted(set(by_id.keys()) - covered_ids)
    if missing_from_tracks:
        errors.append(f'Problems not assigned to any track: {missing_from_tracks}')

    for pid in by_id:
        t = theory_map.get(str(pid))
        if not isinstance(t, dict):
            errors.append(f'#{pid}: missing theoryByProblemId entry')
            continue
        for tfield in ('whereUsed', 'whyItMatters', 'diagram', 'diagramCaption'):
            if not isinstance(t.get(tfield), str) or not t.get(tfield, '').strip():
                errors.append(f'#{pid}: theory missing {tfield}')
        for tlist in ('mathIntuition', 'keyFormulas'):
            if not isinstance(t.get(tlist), list) or len(t[tlist]) == 0:
                errors.append(f'#{pid}: theory {tlist} must be non-empty list')

    return errors


def verify_python_problem(problem: dict) -> list[str]:
    pid = problem['id']
    errors: list[str] = []
    user_globals: dict = {}

    try:
        exec(compile(problem['referenceSolution'], f'ref_{pid}.py', 'exec'), user_globals)
    except Exception:
        errors.append(f'#{pid} referenceSolution compile/exec error:\n{traceback.format_exc()}')
        return errors

    run_snippet = problem.get('runSnippet')
    if isinstance(run_snippet, str) and run_snippet.strip():
        snippet_ns = user_globals.copy()
        try:
            exec(compile(run_snippet, f'snippet_{pid}.py', 'exec'), snippet_ns)
        except Exception:
            errors.append(f'#{pid} runSnippet failed:\n{traceback.format_exc()}')

    for test in problem['tests']:
        test_ns = user_globals.copy()
        try:
            exec(compile(test['code'], f'test_{pid}_{test["name"]}.py', 'exec'), test_ns)
        except Exception:
            errors.append(
                f'#{pid} test {test["name"]!r} failed on referenceSolution:\n{traceback.format_exc()}'
            )

    starter_globals: dict = {}
    starter_passed = 0
    try:
        exec(compile(problem['starterCode'], f'starter_{pid}.py', 'exec'), starter_globals)
        for test in problem['tests']:
            test_ns = starter_globals.copy()
            try:
                exec(compile(test['code'], f'starter_test_{pid}.py', 'exec'), test_ns)
                starter_passed += 1
            except Exception:
                pass
    except Exception:
        pass

    if starter_passed == len(problem['tests']):
        errors.append(f'#{pid} starterCode unexpectedly passes ALL {starter_passed} tests')

    return errors


def verify_sql_problem(problem: dict) -> list[str]:
    pid = problem['id']
    errors: list[str] = []
    ref_sql = problem['referenceSolution']

    fixture_sql = problem.get('sampleFixtureSql', '')
    if fixture_sql:
        db = sqlite3.connect(':memory:')
        try:
            db.executescript(fixture_sql)
            cur = db.execute(ref_sql)
            if cur.description is None:
                errors.append(f'#{pid} referenceSolution returned no columns on sampleFixtureSql')
            else:
                cur.fetchall()
        except Exception:
            errors.append(
                f'#{pid} referenceSolution failed on sampleFixtureSql:\n{traceback.format_exc()}'
            )
        finally:
            db.close()

    for test in problem['tests']:
        ns = {'submitted_sql': ref_sql, 'sqlite3': sqlite3}
        try:
            exec(compile(test['code'], f'sql_test_{pid}_{test["name"]}.py', 'exec'), ns)
        except Exception:
            errors.append(
                f'#{pid} SQL test {test["name"]!r} failed on referenceSolution:\n{traceback.format_exc()}'
            )

    starter_passed = 0
    for test in problem['tests']:
        ns = {'submitted_sql': problem['starterCode'], 'sqlite3': sqlite3}
        try:
            exec(compile(test['code'], f'sql_starter_{pid}.py', 'exec'), ns)
            starter_passed += 1
        except Exception:
            pass

    if starter_passed == len(problem['tests']):
        errors.append(f'#{pid} SQL starterCode unexpectedly passes ALL {starter_passed} tests')

    return errors


def main() -> int:
    catalog = load_catalog()
    problems = catalog['problems']
    tracks = catalog['learningTracks']
    theory_map = catalog.get('theoryByProblemId', {})

    errors = validate_metadata(problems, tracks, theory_map)
    total_tests = 0

    for problem in problems:
        total_tests += len(problem.get('tests', []))
        if problem.get('language') == 'sql':
            errors.extend(verify_sql_problem(problem))
        else:
            errors.extend(verify_python_problem(problem))

    if errors:
        print(f'FAILED with {len(errors)} error(s):', file=sys.stderr)
        for err in errors:
            print('---', file=sys.stderr)
            print(err, file=sys.stderr)
        return 1

    print(
        f'VERIFIED {len(problems)} problems, {len(tracks)} learning tracks, and {total_tests} tests successfully.'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
