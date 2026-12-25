import { supabase } from './lib/supabaseClient'

export type ArenaMatchRecord = {
  id: string
  playedAt: string
  mode: 'quick' | 'ghost' | 'private'
  roomCode?: string
  problemId: number
  problemTitle: string
  topic: string
  difficulty: 'Easy' | 'Medium' | 'Hard'
  opponentName: string
  passed: number
  total: number
  totalScore: number
  opponentScore: number
  eloDelta: number
  eloAfter: number
  elapsedSeconds: number
  won: boolean
}

export type ActiveArenaSnapshot = {
  problemId: number
  mode: 'quick' | 'ghost' | 'private'
  roomCode?: string
  opponentName: string
  startedAtMs: number
  targetOpponentSeconds: number
  userPassed: number
  bestDurationMs: number
}

export type PersistedProgress = {
  completedIds: number[]
  drafts: Record<string, string>
  notes: Record<string, string>
  activityByDate?: Record<string, number>
  arenaElo?: number
  arenaHistory?: ArenaMatchRecord[]
}

export const COMPLETED_IDS_KEY = 'mlprob.completedIds.v1'
export const DRAFT_KEY_PREFIX = 'mlprob.draft.v1.'
export const NOTE_KEY_PREFIX = 'mlprob.note.v1.'
export const ACTIVITY_KEY = 'mlprob.activity.v1'
export const ARENA_ELO_KEY = 'mlprob.arenaElo.v1'
export const ARENA_HISTORY_KEY = 'mlprob.arenaHistory.v1'
export const ARENA_ACTIVE_KEY = 'mlprob.arenaActive.v1'

let syncTimer: number | undefined
let activeSupabaseUserId: string | null = null

export function setActiveSupabaseUserId(userId: string | null) {
  activeSupabaseUserId = userId
}

export function getLocalDateKey(date: Date = new Date()): string {
  const y = date.getFullYear()
  const m = String(date.getMonth() + 1).padStart(2, '0')
  const d = String(date.getDate()).padStart(2, '0')
  return `${y}-${m}-${d}`
}

function collectLocalStorageMap(prefix: string): Record<string, string> {
  const result: Record<string, string> = {}
  try {
    for (let i = 0; i < window.localStorage.length; i += 1) {
      const key = window.localStorage.key(i)
      if (!key || !key.startsWith(prefix)) continue
      const idPart = key.slice(prefix.length)
      const val = window.localStorage.getItem(key)
      if (val !== null) {
        result[idPart] = val
      }
    }
  } catch {
    // Ignore storage access errors cleanly.
  }
  return result
}

export function readCompletedIdsLocal(): number[] {
  try {
    const raw = window.localStorage.getItem(COMPLETED_IDS_KEY)
    if (!raw) return []
    const parsed: unknown = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed.filter((value): value is number => typeof value === 'number')
  } catch {
    return []
  }
}

export function writeCompletedIdsLocal(ids: number[]) {
  try {
    window.localStorage.setItem(COMPLETED_IDS_KEY, JSON.stringify(ids))
  } catch {
    // Ignore quota errors cleanly.
  }
  scheduleDiskSync()
}

export function readActivityLocal(): Record<string, number> {
  try {
    const raw = window.localStorage.getItem(ACTIVITY_KEY)
    if (!raw) return {}
    const parsed: unknown = JSON.parse(raw)
    if (typeof parsed !== 'object' || parsed === null) return {}
    const clean: Record<string, number> = {}
    for (const [k, v] of Object.entries(parsed)) {
      if (/^\d{4}-\d{2}-\d{2}$/.test(k) && typeof v === 'number' && v > 0) {
        clean[k] = v
      }
    }
    return clean
  } catch {
    return {}
  }
}

export function ensureActivitySyncedWithSolved(
  completedIds: number[],
  activity: Record<string, number>,
): Record<string, number> {
  const hasAnyActivity = Object.values(activity).some((v) => typeof v === 'number' && v > 0)
  if (hasAnyActivity || completedIds.length === 0) {
    return activity
  }
  const today = getLocalDateKey()
  const synced = { ...activity, [today]: completedIds.length }
  try {
    window.localStorage.setItem(ACTIVITY_KEY, JSON.stringify(synced))
  } catch {
    // Ignore quota errors cleanly.
  }
  scheduleDiskSync()
  return synced
}

export function recordActivityToday(): Record<string, number> {
  const current = readActivityLocal()
  const today = getLocalDateKey()
  const next = { ...current, [today]: (current[today] ?? 0) + 1 }
  try {
    window.localStorage.setItem(ACTIVITY_KEY, JSON.stringify(next))
  } catch {
    // Ignore quota errors cleanly.
  }
  scheduleDiskSync()
  return next
}

export function readArenaEloLocal(): number {
  try {
    const raw = window.localStorage.getItem(ARENA_ELO_KEY)
    if (!raw) return 1200
    const parsed = Number(raw)
    return Number.isFinite(parsed) && parsed > 0 ? Math.round(parsed) : 1200
  } catch {
    return 1200
  }
}

export function writeArenaEloLocal(elo: number) {
  try {
    window.localStorage.setItem(ARENA_ELO_KEY, String(Math.round(elo)))
  } catch {
    // Ignore quota errors cleanly.
  }
  scheduleDiskSync()
}

export function readArenaHistoryLocal(): ArenaMatchRecord[] {
  try {
    const raw = window.localStorage.getItem(ARENA_HISTORY_KEY)
    if (!raw) return []
    const parsed: unknown = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed.filter(
      (item): item is ArenaMatchRecord =>
        typeof item === 'object' &&
        item !== null &&
        typeof (item as ArenaMatchRecord).id === 'string' &&
        typeof (item as ArenaMatchRecord).problemId === 'number',
    )
  } catch {
    return []
  }
}

export function appendArenaHistoryLocal(record: ArenaMatchRecord): ArenaMatchRecord[] {
  const next = [record, ...readArenaHistoryLocal()].slice(0, 50)
  try {
    window.localStorage.setItem(ARENA_HISTORY_KEY, JSON.stringify(next))
  } catch {
    // Ignore quota errors cleanly.
  }
  scheduleDiskSync()
  return next
}

export function readActiveArenaLocal(): ActiveArenaSnapshot | null {
  try {
    const raw = window.localStorage.getItem(ARENA_ACTIVE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as Partial<ActiveArenaSnapshot>
    if (
      typeof parsed === 'object' &&
      parsed !== null &&
      typeof parsed.problemId === 'number' &&
      typeof parsed.startedAtMs === 'number'
    ) {
      return parsed as ActiveArenaSnapshot
    }
    return null
  } catch {
    return null
  }
}

export function writeActiveArenaLocal(snapshot: ActiveArenaSnapshot | null) {
  try {
    if (snapshot === null) {
      window.localStorage.removeItem(ARENA_ACTIVE_KEY)
    } else {
      window.localStorage.setItem(ARENA_ACTIVE_KEY, JSON.stringify(snapshot))
    }
  } catch {
    // Ignore storage errors cleanly.
  }
}

export function readDraftLocal(problemId: number, fallback: string): string {
  try {
    return window.localStorage.getItem(`${DRAFT_KEY_PREFIX}${problemId}`) ?? fallback
  } catch {
    return fallback
  }
}

export function writeDraftLocal(problemId: number, code: string) {
  try {
    window.localStorage.setItem(`${DRAFT_KEY_PREFIX}${problemId}`, code)
  } catch {
    // Ignore quota errors cleanly.
  }
  scheduleDiskSync()
}

export function readNoteLocal(problemId: number): string {
  try {
    return window.localStorage.getItem(`${NOTE_KEY_PREFIX}${problemId}`) ?? ''
  } catch {
    return ''
  }
}

export function writeNoteLocal(problemId: number, note: string) {
  try {
    if (note.trim().length === 0) {
      window.localStorage.removeItem(`${NOTE_KEY_PREFIX}${problemId}`)
    } else {
      window.localStorage.setItem(`${NOTE_KEY_PREFIX}${problemId}`, note)
    }
  } catch {
    // Ignore quota errors cleanly.
  }
  scheduleDiskSync()
}

export function readSnapshot(): PersistedProgress {
  return {
    completedIds: readCompletedIdsLocal(),
    drafts: collectLocalStorageMap(DRAFT_KEY_PREFIX),
    notes: collectLocalStorageMap(NOTE_KEY_PREFIX),
    activityByDate: readActivityLocal(),
    arenaElo: readArenaEloLocal(),
    arenaHistory: readArenaHistoryLocal(),
  }
}

async function pushProgressToSupabase(userId: string, snapshot: PersistedProgress): Promise<void> {
  if (!supabase) return
  try {
    await supabase.from('user_progress').upsert(
      {
        user_id: userId,
        completed_ids: snapshot.completedIds,
        drafts: snapshot.drafts,
        notes: snapshot.notes,
        activity_by_date: snapshot.activityByDate ?? {},
        arena_elo: snapshot.arenaElo ?? 1200,
        arena_history: snapshot.arenaHistory ?? [],
        updated_at: new Date().toISOString(),
      },
      { onConflict: 'user_id' },
    )
  } catch {
    // Cloud sync errors leave localStorage intact cleanly.
  }
}

export function scheduleDiskSync() {
  if (typeof window === 'undefined') return
  if (syncTimer !== undefined) {
    window.clearTimeout(syncTimer)
  }
  syncTimer = window.setTimeout(() => {
    syncTimer = undefined
    const snapshot = readSnapshot()
    void fetch('/api/progress', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(snapshot),
    }).catch(() => {
      // Running as static build without local dev server; localStorage remains active.
    })
    if (activeSupabaseUserId) {
      void pushProgressToSupabase(activeSupabaseUserId, snapshot)
    }
  }, 350)
}

export function mergeProgressSnapshots(
  local: PersistedProgress,
  remote: Partial<PersistedProgress>,
): PersistedProgress {
  const remoteIds = Array.isArray(remote.completedIds)
    ? remote.completedIds.filter((v): v is number => typeof v === 'number')
    : []
  const mergedIds = Array.from(new Set([...local.completedIds, ...remoteIds])).sort(
    (a, b) => a - b,
  )

  const mergedDrafts: Record<string, string> = {
    ...(typeof remote.drafts === 'object' && remote.drafts ? remote.drafts : {}),
    ...local.drafts,
  }
  const mergedNotes: Record<string, string> = {
    ...(typeof remote.notes === 'object' && remote.notes ? remote.notes : {}),
    ...local.notes,
  }

  const mergedActivity: Record<string, number> = {
    ...(typeof remote.activityByDate === 'object' && remote.activityByDate
      ? remote.activityByDate
      : {}),
  }
  for (const [day, count] of Object.entries(local.activityByDate ?? {})) {
    mergedActivity[day] = Math.max(mergedActivity[day] ?? 0, count)
  }
  const syncedActivity = ensureActivitySyncedWithSolved(mergedIds, mergedActivity)

  const mergedElo =
    typeof local.arenaElo === 'number' && local.arenaElo !== 1200
      ? local.arenaElo
      : typeof remote.arenaElo === 'number'
        ? remote.arenaElo
        : 1200

  const localHist = local.arenaHistory ?? []
  const remoteHist = Array.isArray(remote.arenaHistory) ? remote.arenaHistory : []
  const seenHist = new Set(localHist.map((h) => h.id))
  const mergedHistory = [
    ...localHist,
    ...remoteHist.filter((h) => !seenHist.has(h.id)),
  ].slice(0, 50)

  try {
    window.localStorage.setItem(COMPLETED_IDS_KEY, JSON.stringify(mergedIds))
    window.localStorage.setItem(ACTIVITY_KEY, JSON.stringify(syncedActivity))
    window.localStorage.setItem(ARENA_ELO_KEY, String(Math.round(mergedElo)))
    window.localStorage.setItem(ARENA_HISTORY_KEY, JSON.stringify(mergedHistory))
    for (const [id, code] of Object.entries(mergedDrafts)) {
      if (window.localStorage.getItem(`${DRAFT_KEY_PREFIX}${id}`) === null) {
        window.localStorage.setItem(`${DRAFT_KEY_PREFIX}${id}`, code)
      }
    }
    for (const [id, note] of Object.entries(mergedNotes)) {
      if (window.localStorage.getItem(`${NOTE_KEY_PREFIX}${id}`) === null && note.trim()) {
        window.localStorage.setItem(`${NOTE_KEY_PREFIX}${id}`, note)
      }
    }
  } catch {
    // Ignore storage access errors cleanly.
  }

  return {
    completedIds: mergedIds,
    drafts: mergedDrafts,
    notes: mergedNotes,
    activityByDate: syncedActivity,
    arenaElo: mergedElo,
    arenaHistory: mergedHistory,
  }
}

export async function hydrateProgressFromDisk(): Promise<PersistedProgress> {
  const local = readSnapshot()
  try {
    const res = await fetch('/api/progress', { cache: 'no-store' })
    if (!res.ok) return local
    const remote = (await res.json()) as Partial<PersistedProgress>
    return mergeProgressSnapshots(local, remote)
  } catch {
    return local
  }
}

type SupabaseProgressRow = {
  completed_ids?: number[] | null
  drafts?: Record<string, string> | null
  notes?: Record<string, string> | null
  activity_by_date?: Record<string, number> | null
  arena_elo?: number | null
  arena_history?: ArenaMatchRecord[] | null
}

export async function hydrateProgressFromSupabase(
  userId: string,
): Promise<PersistedProgress | null> {
  if (!supabase) return null
  const local = readSnapshot()
  try {
    const { data, error } = await supabase
      .from('user_progress')
      .select('completed_ids,drafts,notes,activity_by_date,arena_elo,arena_history')
      .eq('user_id', userId)
      .maybeSingle<SupabaseProgressRow>()

    if (error) return null

    if (!data) {
      await pushProgressToSupabase(userId, local)
      return local
    }

    const remote: Partial<PersistedProgress> = {
      completedIds: Array.isArray(data.completed_ids) ? data.completed_ids : [],
      drafts: data.drafts ?? {},
      notes: data.notes ?? {},
      activityByDate: data.activity_by_date ?? {},
      arenaElo: typeof data.arena_elo === 'number' ? data.arena_elo : 1200,
      arenaHistory: Array.isArray(data.arena_history) ? data.arena_history : [],
    }
    const merged = mergeProgressSnapshots(local, remote)
    await pushProgressToSupabase(userId, merged)
    return merged
  } catch {
    return null
  }
}

export type HeatmapCell = {
  date: string
  count: number
  level: 0 | 1 | 2 | 3 | 4
}

export function buildActivitySummary(
  activityByDate: Record<string, number>,
  days: number = 90,
): { streakDays: number; activeDaysCount: number; cells: HeatmapCell[] } {
  const cells: HeatmapCell[] = []
  const now = new Date()

  for (let offset = days - 1; offset >= 0; offset -= 1) {
    const d = new Date(now)
    d.setDate(now.getDate() - offset)
    const key = getLocalDateKey(d)
    const count = activityByDate[key] ?? 0
    const level: 0 | 1 | 2 | 3 | 4 =
      count <= 0 ? 0 : count === 1 ? 1 : count <= 3 ? 2 : count <= 5 ? 3 : 4
    cells.push({ date: key, count, level })
  }

  let streakDays = 0
  const cursor = new Date(now)
  const todayKey = getLocalDateKey(cursor)
  if ((activityByDate[todayKey] ?? 0) === 0) {
    cursor.setDate(cursor.getDate() - 1)
  }
  while ((activityByDate[getLocalDateKey(cursor)] ?? 0) > 0) {
    streakDays += 1
    cursor.setDate(cursor.getDate() - 1)
  }

  const activeDaysCount = cells.filter((c) => c.count > 0).length
  return { streakDays, activeDaysCount, cells }
}
