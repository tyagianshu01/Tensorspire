import type { Problem } from '../problems'
import type { ArenaMode } from './ArenaLobby'

export function normalizeRoomCode(code: string): string {
  return code.trim().toUpperCase().replace(/[^A-Z0-9-]/g, '')
}

export function hashRoomCode(code: string): number {
  const normalized = normalizeRoomCode(code)
  let h = 2166136261
  for (let i = 0; i < normalized.length; i += 1) {
    h ^= normalized.charCodeAt(i)
    h = Math.imul(h, 16777619)
  }
  return h >>> 0
}

export function resolveProblemFromRoomCode(code: string, bank: Problem[]): Problem {
  const normalized = normalizeRoomCode(code)
  if (!normalized || bank.length === 0) return bank[0]
  const idx = hashRoomCode(normalized) % bank.length
  return bank[idx] ?? bank[0]
}

export function generateRandomCodeString(): string {
  const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'
  let out = 'TS-'
  for (let i = 0; i < 4; i += 1) {
    out += chars[Math.floor(Math.random() * chars.length)]
  }
  return out
}

export function generateRoomCodeForFilter(
  bank: Problem[],
  topic: string,
  difficulty: string,
): string {
  const matchingIds = new Set(
    bank
      .filter((p) => (topic === 'all' || p.topic === topic) && (difficulty === 'all' || p.difficulty === difficulty))
      .map((p) => p.id),
  )
  if (matchingIds.size === 0) {
    return generateRandomCodeString()
  }
  // Search deterministic TS-XXXX candidates so both creator and joiner hash to the exact same problem
  for (let attempt = 0; attempt < 400; attempt += 1) {
    const candidate = generateRandomCodeString()
    const resolved = resolveProblemFromRoomCode(candidate, bank)
    if (matchingIds.has(resolved.id)) {
      return candidate
    }
  }
  return generateRandomCodeString()
}

export function computeBenchmarkOpponentSeconds(problem: Problem): number {
  const diffBase =
    problem.difficulty === 'Easy' ? 95 : problem.difficulty === 'Medium' ? 165 : 255
  const testFactor = Math.max(0, problem.tests.length - 10) * 3
  return diffBase + testFactor
}

export function estimateEfficiencyScore(
  code: string,
  durationMs: number,
  passed: number,
  total: number,
  language: 'python' | 'sql',
): number {
  if (passed === 0 || total === 0) return 0
  const ratio = passed / total
  const perTestMs = durationMs / total
  // Pyodide/SQLite baseline latency score (0..18)
  const latencyScore = perTestMs <= 18 ? 18 : perTestMs <= 45 ? 15 : perTestMs <= 90 ? 12 : 8
  // Structural cleanliness / vectorization heuristic (0..7)
  let structureScore = 7
  if (language === 'python') {
    const nestedLoops = (code.match(/\b(for|while)\b/g) ?? []).length
    if (nestedLoops >= 3) structureScore = 4
  }
  return Math.max(0, Math.min(25, Math.round((latencyScore + structureScore) * ratio)))
}

export function pickOpponentLabel(mode: ArenaMode, seedCode?: string): string {
  if (mode === 'ghost') return 'TensorSpire Benchmark'
  if (mode === 'private') return seedCode ? `Peer (${normalizeRoomCode(seedCode)})` : 'Private Peer'
  const handles = ['k_eigen', 'grad_niko', 'sql_sara', 'matrix_dev', 'bayes_lin']
  return handles[Math.floor(Math.random() * handles.length)] ?? 'bayes_lin'
}
