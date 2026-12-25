import type { User } from '@supabase/supabase-js'
import {
  BarChart2,
  BookOpen,
  Bug,
  CheckCircle2,
  Cloud,
  Compass,
  Flame,
  LayoutGrid,
  LayoutList,
  LogOut,
  Search,
  Swords,
  X,
} from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import './App.css'
import { ArenaLobby, type ArenaLaunchConfig, type ArenaMode } from './components/ArenaLobby'
import { ArenaMatchHUD, type ArenaMatchSummary } from './components/ArenaMatchHUD'
import {
  computeBenchmarkOpponentSeconds,
  estimateEfficiencyScore,
  normalizeRoomCode,
  pickOpponentLabel,
  resolveProblemFromRoomCode,
} from './components/arenaUtils'
import {
  ArenaSocketClient,
  type ArenaServerMessage,
  getOrCreatePlayerId,
  readPlayerHandle,
  type WsConnectionStatus,
  writePlayerHandle,
} from './components/arenaWsClient'
import { AuthModal } from './components/AuthModal'
import { DailyStreakBanner } from './components/DailyStreakBanner'
import { Pagination } from './components/Pagination'
import { TopicThumbnail } from './components/TopicThumbnail'
import { TrackCard } from './components/TrackCard'
import { supabase } from './lib/supabaseClient'
import { ProblemWorkspace } from './ProblemWorkspace'
import {
  appendArenaHistoryLocal,
  type ArenaMatchRecord,
  buildActivitySummary,
  ensureActivitySyncedWithSolved,
  getLocalDateKey,
  hydrateProgressFromDisk,
  hydrateProgressFromSupabase,
  NOTE_KEY_PREFIX,
  readActiveArenaLocal,
  readActivityLocal,
  readArenaEloLocal,
  readArenaHistoryLocal,
  readCompletedIdsLocal,
  readDraftLocal,
  readNoteLocal,
  recordActivityToday,
  setActiveSupabaseUserId,
  writeActiveArenaLocal,
  writeArenaEloLocal,
  writeCompletedIdsLocal,
} from './progressStore'
import {
  type Difficulty,
  type ExerciseLanguage,
  learningTracks,
  type Problem,
  problems,
} from './problems'

type PrimaryNavTab = 'catalog' | 'tracks' | 'arena' | 'progress'
type CollectionFilter = 'all' | 'debugging' | `topic:${string}`
type StatusFilter = 'all' | 'todo' | 'solved' | 'noted'
type SortOption = 'id' | 'difficulty' | 'time'
type CatalogViewMode = 'list' | 'grid'

const DIFFICULTY_RANK: Record<Difficulty, number> = {
  Easy: 0,
  Medium: 1,
  Hard: 2,
}

const TOPIC_ORDER = [
  'NumPy',
  'Linear algebra',
  'Data preparation',
  'Pandas',
  'SQL',
  'Statistics',
  'Metrics',
  'Machine learning',
]

const TOTAL_LOCAL_CHECKS = problems.reduce((sum, p) => sum + p.tests.length, 0)

type ArenaMatchState = {
  problem: Problem
  mode: ArenaMode
  roomCode?: string
  opponentName: string
  startedAtMs: number
  userPassed: number
  bestDurationMs: number
  opponentPassed: number
  opponentStatus: 'coding' | 'testing' | 'submitted'
  elapsedSeconds: number
  targetOpponentSeconds: number
  isLiveMultiplayer?: boolean
  opponentDisconnected?: boolean
  opponentSubmittedScore?: {
    totalScore: number
    runtimeMs: number
    passed: number
  }
  summary: ArenaMatchSummary | null
}

function readInitialNotedIds(bank: Problem[]): number[] {
  const noted: number[] = []
  try {
    for (const problem of bank) {
      const value = window.localStorage.getItem(`${NOTE_KEY_PREFIX}${problem.id}`)
      if (value && value.trim().length > 0) {
        noted.push(problem.id)
      }
    }
  } catch {
    // Ignore storage restrictions cleanly.
  }
  return noted
}

function parseEstimatedMinutes(time: string) {
  const match = /\d+/.exec(time)
  return match ? Number(match[0]) : 30
}

function isDebuggingProblem(problem: Problem) {
  return problem.tags.includes('debugging')
}

function formatCompactTime(time: string) {
  return time.replace(/\s*min\b/i, 'm')
}

function selectDailyProblem(bank: Problem[]): Problem {
  const dateKey = getLocalDateKey()
  let hash = 0
  for (let i = 0; i < dateKey.length; i += 1) {
    hash = (hash * 31 + dateKey.charCodeAt(i)) >>> 0
  }
  return bank[hash % bank.length] ?? bank[0]
}

function pickArenaProblem(config: ArenaLaunchConfig): Problem {
  if (config.mode === 'private' && config.roomCode) {
    return resolveProblemFromRoomCode(config.roomCode, problems)
  }
  const pool = problems.filter((p) => {
    if (config.topic !== 'all' && p.topic !== config.topic) return false
    if (config.difficulty !== 'all' && p.difficulty !== config.difficulty) return false
    return true
  })
  const candidates = pool.length > 0 ? pool : problems
  return candidates[Math.floor(Math.random() * candidates.length)] ?? problems[0]
}

function computeOpponentProgress(elapsedSeconds: number, targetSeconds: number, totalTests: number) {
  const safeTotal = Math.max(1, totalTests)
  const fraction = Math.min(1, elapsedSeconds / Math.max(1, targetSeconds))
  const oppPassed =
    fraction >= 1
      ? safeTotal
      : Math.min(safeTotal - 1, Math.floor(Math.pow(fraction, 1.35) * safeTotal))
  const oppStatus: ArenaMatchState['opponentStatus'] =
    fraction >= 1 ? 'submitted' : fraction >= 0.55 ? 'testing' : 'coding'
  return { oppPassed, oppStatus }
}

function restoreInitialArenaMatch(): ArenaMatchState | null {
  const snap = readActiveArenaLocal()
  if (!snap) return null
  const prob = problems.find((p) => p.id === snap.problemId)
  if (!prob) return null
  const elapsedSeconds = Math.max(0, Math.floor((Date.now() - snap.startedAtMs) / 1000))
  const { oppPassed, oppStatus } = computeOpponentProgress(
    elapsedSeconds,
    snap.targetOpponentSeconds,
    prob.tests.length,
  )
  return {
    problem: prob,
    mode: snap.mode,
    roomCode: snap.roomCode,
    opponentName: snap.opponentName,
    startedAtMs: snap.startedAtMs,
    userPassed: snap.userPassed ?? 0,
    bestDurationMs: snap.bestDurationMs ?? 0,
    opponentPassed: oppPassed,
    opponentStatus: oppStatus,
    elapsedSeconds,
    targetOpponentSeconds: snap.targetOpponentSeconds,
    summary: null,
  }
}

export function App() {
  const [activeNav, setActiveNav] = useState<PrimaryNavTab>('catalog')
  const [activeProblemId, setActiveProblemId] = useState<number | null>(null)
  const [solvedIds, setSolvedIds] = useState<number[]>(readCompletedIdsLocal)
  const [notedIds, setNotedIds] = useState<number[]>(() => readInitialNotedIds(problems))
  const [activityByDate, setActivityByDate] = useState<Record<string, number>>(() =>
    ensureActivitySyncedWithSolved(readCompletedIdsLocal(), readActivityLocal()),
  )
  const [arenaElo, setArenaElo] = useState<number>(readArenaEloLocal)
  const [arenaHistory, setArenaHistory] = useState<ArenaMatchRecord[]>(readArenaHistoryLocal)

  const [collectionFilter, setCollectionFilter] = useState<CollectionFilter>('all')
  const [selectedTrackId, setSelectedTrackId] = useState<string | null>(null)
  const [languageFilter, setLanguageFilter] = useState<'all' | ExerciseLanguage>('all')
  const [difficultyFilter, setDifficultyFilter] = useState<'all' | Difficulty>('all')
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all')
  const [sortBy, setSortBy] = useState<SortOption>('id')
  const [searchQuery, setSearchQuery] = useState<string>('')

  const [viewMode, setViewMode] = useState<CatalogViewMode>('list')
  const [pageSize, setPageSize] = useState<number>(12)
  const [currentPage, setCurrentPage] = useState<number>(1)
  const [focusedRowIndex, setFocusedRowIndex] = useState<number>(-1)

  const [arenaSearching, setArenaSearching] = useState<boolean>(false)
  const [arenaMatch, setArenaMatch] = useState<ArenaMatchState | null>(restoreInitialArenaMatch)
  const [wsStatus, setWsStatus] = useState<WsConnectionStatus>('disconnected')
  const [playerHandle, setPlayerHandle] = useState<string>(readPlayerHandle)
  const [waitingRoom, setWaitingRoom] = useState<{ code: string; problemId: number } | null>(null)
  const [arenaError, setArenaError] = useState<string | null>(null)
  const [authUser, setAuthUser] = useState<User | null>(null)
  const [authModalOpen, setAuthModalOpen] = useState<boolean>(false)

  const searchInputRef = useRef<HTMLInputElement | null>(null)
  const arenaSocketRef = useRef<ArenaSocketClient | null>(null)
  const pendingLaunchConfigRef = useRef<ArenaLaunchConfig | null>(null)
  const playerIdRef = useRef<string>(getOrCreatePlayerId())
  const wsMessageHandlerRef = useRef<(msg: ArenaServerMessage) => void>(() => {})

  useEffect(() => {
    let active = true
    const applyHydrated = (data: {
      completedIds: number[]
      notes: Record<string, string>
      activityByDate?: Record<string, number>
      arenaElo?: number
      arenaHistory?: ArenaMatchRecord[]
    }) => {
      if (!active) return
      setSolvedIds(data.completedIds)
      if (data.activityByDate) setActivityByDate(data.activityByDate)
      if (typeof data.arenaElo === 'number') setArenaElo(data.arenaElo)
      if (Array.isArray(data.arenaHistory)) setArenaHistory(data.arenaHistory)
      const diskNoted = Object.entries(data.notes)
        .filter(([, text]) => text.trim().length > 0)
        .map(([id]) => Number(id))
        .filter((id) => Number.isFinite(id))
      if (diskNoted.length > 0) {
        setNotedIds((prev) => Array.from(new Set([...prev, ...diskNoted])))
      }
    }

    void hydrateProgressFromDisk().then(applyHydrated)

    if (!supabase) {
      return () => {
        active = false
      }
    }

    const syncSessionUser = (user: User | null) => {
      if (!active) return
      setAuthUser(user)
      setActiveSupabaseUserId(user ? user.id : null)
      if (user) {
        void hydrateProgressFromSupabase(user.id).then((cloudData) => {
          if (cloudData) applyHydrated(cloudData)
        })
      }
    }

    void supabase.auth.getSession().then(({ data }) => {
      syncSessionUser(data.session?.user ?? null)
    })

    const { data: sub } = supabase.auth.onAuthStateChange((_event, session) => {
      syncSessionUser(session?.user ?? null)
    })

    return () => {
      active = false
      sub.subscription.unsubscribe()
    }
  }, [])

  const isArenaLive = arenaMatch !== null && arenaMatch.summary === null
  const shouldConnectArenaWs = activeNav === 'arena' || arenaMatch !== null

  useEffect(() => {
    if (!shouldConnectArenaWs) {
      arenaSocketRef.current?.disconnect()
      arenaSocketRef.current = null
      return
    }
    const client = new ArenaSocketClient(
      (msg) => wsMessageHandlerRef.current(msg),
      (status) => setWsStatus(status),
    )
    arenaSocketRef.current = client
    client.connect()
    return () => {
      client.disconnect()
      arenaSocketRef.current = null
    }
  }, [shouldConnectArenaWs])

  // Ticker advances match clock; for Ghost Duel it simulates opponent pacing, while live 1v1 uses WebSocket updates
  useEffect(() => {
    if (!isArenaLive) return
    const timer = window.setInterval(() => {
      setArenaMatch((prev) => {
        if (!prev || prev.summary) return prev
        const nextElapsed = Math.max(0, Math.floor((Date.now() - prev.startedAtMs) / 1000))
        if (prev.isLiveMultiplayer) {
          return {
            ...prev,
            elapsedSeconds: nextElapsed,
          }
        }
        const { oppPassed, oppStatus } = computeOpponentProgress(
          nextElapsed,
          prev.targetOpponentSeconds,
          prev.problem.tests.length,
        )
        return {
          ...prev,
          elapsedSeconds: nextElapsed,
          opponentPassed: Math.max(prev.opponentPassed, oppPassed),
          opponentStatus: oppStatus,
        }
      })
    }, 1000)
    return () => window.clearInterval(timer)
  }, [isArenaLive])

  const problemsById = useMemo(
    () => new Map<number, Problem>(problems.map((problem) => [problem.id, problem])),
    [],
  )
  const solvedSet = useMemo(() => new Set(solvedIds), [solvedIds])
  const notedSet = useMemo(() => new Set(notedIds), [notedIds])

  const activeTrack = useMemo(
    () => learningTracks.find((track) => track.id === selectedTrackId) ?? null,
    [selectedTrackId],
  )

  const dailyProblem = useMemo(() => selectDailyProblem(problems), [])
  const activitySummary = useMemo(
    () => buildActivitySummary(activityByDate, 90),
    [activityByDate],
  )

  const activeProblem = activeProblemId !== null ? problemsById.get(activeProblemId) ?? null : null

  const handleToggleSolved = (id: number, solved: boolean) => {
    setSolvedIds((prev) => {
      const next = solved
        ? Array.from(new Set([...prev, id]))
        : prev.filter((item) => item !== id)
      writeCompletedIdsLocal(next)
      return next
    })
    if (solved) {
      setActivityByDate(recordActivityToday())
    }
  }

  const handleNoteChange = (problemId: number, hasNote: boolean) => {
    setNotedIds((prev) => {
      if (hasNote) {
        return prev.includes(problemId) ? prev : [...prev, problemId]
      }
      return prev.filter((item) => item !== problemId)
    })
  }

  const nextRecommendedProblem = useMemo(() => {
    for (const track of learningTracks) {
      for (const pid of track.problemIds) {
        if (!solvedSet.has(pid)) {
          return problemsById.get(pid) ?? null
        }
      }
    }
    return problems[0] ?? null
  }, [problemsById, solvedSet])

  const topicStats = useMemo(() => {
    const stats = new Map<string, { total: number; solved: number }>()
    for (const topic of TOPIC_ORDER) {
      stats.set(topic, { total: 0, solved: 0 })
    }
    for (const problem of problems) {
      const entry = stats.get(problem.topic) ?? { total: 0, solved: 0 }
      entry.total += 1
      if (solvedSet.has(problem.id)) {
        entry.solved += 1
      }
      stats.set(problem.topic, entry)
    }
    return Array.from(stats.entries())
  }, [solvedSet])

  const difficultyStats = useMemo(() => {
    const counts: Record<Difficulty, { total: number; solved: number }> = {
      Easy: { total: 0, solved: 0 },
      Medium: { total: 0, solved: 0 },
      Hard: { total: 0, solved: 0 },
    }
    for (const p of problems) {
      counts[p.difficulty].total += 1
      if (solvedSet.has(p.id)) counts[p.difficulty].solved += 1
    }
    return counts
  }, [solvedSet])

  const filteredProblems = useMemo(() => {
    const trackSet = activeTrack ? new Set(activeTrack.problemIds) : null
    const trackOrderIndex = activeTrack
      ? new Map(activeTrack.problemIds.map((pid, idx) => [pid, idx]))
      : null
    const needle = searchQuery.trim().toLowerCase()

    const list = problems.filter((problem) => {
      if (collectionFilter === 'debugging' && !isDebuggingProblem(problem)) return false
      if (collectionFilter.startsWith('topic:') && problem.topic !== collectionFilter.slice(6)) {
        return false
      }
      if (trackSet && !trackSet.has(problem.id)) return false
      if (languageFilter !== 'all' && problem.language !== languageFilter) return false
      if (difficultyFilter !== 'all' && problem.difficulty !== difficultyFilter) return false

      const isSolved = solvedSet.has(problem.id)
      const hasNote = notedSet.has(problem.id)
      if (statusFilter === 'solved' && !isSolved) return false
      if (statusFilter === 'todo' && isSolved) return false
      if (statusFilter === 'noted' && !hasNote) return false

      if (needle.length > 0) {
        const haystack = [
          String(problem.id),
          problem.title,
          problem.topic,
          problem.signature,
          problem.learningGoal,
          ...problem.tags,
        ]
          .join(' ')
          .toLowerCase()
        if (!haystack.includes(needle)) return false
      }

      return true
    })

    const sorted = [...list]
    if (sortBy === 'id') {
      if (trackOrderIndex) {
        sorted.sort(
          (a, b) =>
            (trackOrderIndex.get(a.id) ?? Number.MAX_SAFE_INTEGER) -
            (trackOrderIndex.get(b.id) ?? Number.MAX_SAFE_INTEGER),
        )
      } else {
        sorted.sort((a, b) => a.id - b.id)
      }
    } else if (sortBy === 'difficulty') {
      sorted.sort(
        (a, b) =>
          DIFFICULTY_RANK[a.difficulty] - DIFFICULTY_RANK[b.difficulty] || a.id - b.id,
      )
    } else {
      sorted.sort(
        (a, b) =>
          parseEstimatedMinutes(a.time) - parseEstimatedMinutes(b.time) || a.id - b.id,
      )
    }

    return sorted
  }, [
    activeTrack,
    collectionFilter,
    difficultyFilter,
    languageFilter,
    notedSet,
    searchQuery,
    solvedSet,
    sortBy,
    statusFilter,
  ])

  const totalPages = Math.max(1, Math.ceil(filteredProblems.length / pageSize))
  const safePage = Math.min(Math.max(1, currentPage), totalPages)
  const paginatedProblems = useMemo(() => {
    const start = (safePage - 1) * pageSize
    return filteredProblems.slice(start, start + pageSize)
  }, [filteredProblems, pageSize, safePage])

  // Keyboard shortcuts: Cmd/Ctrl+K or '/' search, N/P page nav, J/K row focus, Enter open
  useEffect(() => {
    if (activeProblemId !== null || arenaMatch !== null) return

    const handleKeyDown = (event: KeyboardEvent) => {
      const isCmdK = (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k'
      if (isCmdK) {
        event.preventDefault()
        setActiveNav('catalog')
        window.setTimeout(() => {
          searchInputRef.current?.focus()
          searchInputRef.current?.select()
        }, 0)
        return
      }

      if (event.metaKey || event.ctrlKey || event.altKey) return
      const target = event.target as HTMLElement | null
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return
      }

      if (event.key === '/') {
        event.preventDefault()
        setActiveNav('catalog')
        window.setTimeout(() => searchInputRef.current?.focus(), 0)
        return
      }

      if (activeNav !== 'catalog') return

      const lower = event.key.toLowerCase()
      if (lower === 'n') {
        event.preventDefault()
        setCurrentPage((p) => Math.min(totalPages, p + 1))
        setFocusedRowIndex(-1)
      } else if (lower === 'p') {
        event.preventDefault()
        setCurrentPage((p) => Math.max(1, p - 1))
        setFocusedRowIndex(-1)
      } else if (lower === 'j') {
        event.preventDefault()
        if (paginatedProblems.length > 0) {
          setFocusedRowIndex((prev) => Math.min(paginatedProblems.length - 1, prev + 1))
        }
      } else if (lower === 'k') {
        event.preventDefault()
        if (paginatedProblems.length > 0) {
          setFocusedRowIndex((prev) => (prev <= 0 ? 0 : prev - 1))
        }
      } else if (event.key === 'Enter' && focusedRowIndex >= 0) {
        const picked = paginatedProblems[focusedRowIndex]
        if (picked) {
          event.preventDefault()
          setActiveProblemId(picked.id)
        }
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [activeNav, activeProblemId, arenaMatch, focusedRowIndex, paginatedProblems, totalPages])

  const activeFilterChips = useMemo(() => {
    const chips: { key: string; label: string; clear: () => void }[] = []
    if (activeTrack) {
      chips.push({
        key: 'track',
        label: `Track: ${activeTrack.title}`,
        clear: () => {
          setSelectedTrackId(null)
          setCurrentPage(1)
        },
      })
    }
    if (collectionFilter === 'debugging') {
      chips.push({
        key: 'collection',
        label: 'View: Debugging lab',
        clear: () => {
          setCollectionFilter('all')
          setCurrentPage(1)
        },
      })
    } else if (collectionFilter.startsWith('topic:')) {
      chips.push({
        key: 'collection',
        label: `Topic: ${collectionFilter.slice(6)}`,
        clear: () => {
          setCollectionFilter('all')
          setCurrentPage(1)
        },
      })
    }
    if (languageFilter !== 'all') {
      chips.push({
        key: 'lang',
        label: `Lang: ${languageFilter === 'sql' ? 'SQL' : 'Python'}`,
        clear: () => {
          setLanguageFilter('all')
          setCurrentPage(1)
        },
      })
    }
    if (difficultyFilter !== 'all') {
      chips.push({
        key: 'diff',
        label: `Level: ${difficultyFilter}`,
        clear: () => {
          setDifficultyFilter('all')
          setCurrentPage(1)
        },
      })
    }
    if (statusFilter !== 'all') {
      chips.push({
        key: 'status',
        label: `Status: ${statusFilter}`,
        clear: () => {
          setStatusFilter('all')
          setCurrentPage(1)
        },
      })
    }
    if (searchQuery.trim().length > 0) {
      chips.push({
        key: 'query',
        label: `"${searchQuery.trim()}"`,
        clear: () => {
          setSearchQuery('')
          setCurrentPage(1)
        },
      })
    }
    return chips
  }, [activeTrack, collectionFilter, difficultyFilter, languageFilter, searchQuery, statusFilter])

  const resetAllFilters = () => {
    setCollectionFilter('all')
    setSelectedTrackId(null)
    setLanguageFilter('all')
    setDifficultyFilter('all')
    setStatusFilter('all')
    setSearchQuery('')
    setCurrentPage(1)
    setFocusedRowIndex(-1)
  }

  const launchSoloGhostMatch = (
    config: ArenaLaunchConfig,
    pickedOverride?: Problem,
    roomCodeOverride?: string,
  ) => {
    const cleanRoomCode = roomCodeOverride ?? (config.roomCode ? normalizeRoomCode(config.roomCode) : undefined)
    const cleanConfig = { ...config, roomCode: cleanRoomCode }
    const picked = pickedOverride ?? pickArenaProblem(cleanConfig)
    const oppTargetSec = computeBenchmarkOpponentSeconds(picked)
    const oppName = pickOpponentLabel(config.mode, cleanRoomCode)
    const startedAtMs = Date.now()

    writeActiveArenaLocal({
      problemId: picked.id,
      mode: config.mode,
      roomCode: cleanRoomCode,
      opponentName: oppName,
      startedAtMs,
      targetOpponentSeconds: oppTargetSec,
      userPassed: 0,
      bestDurationMs: 0,
    })
    setWaitingRoom(null)
    setArenaSearching(false)
    setArenaError(null)
    setArenaMatch({
      problem: picked,
      mode: config.mode,
      roomCode: cleanRoomCode,
      opponentName: oppName,
      startedAtMs,
      userPassed: 0,
      bestDurationMs: 0,
      opponentPassed: 0,
      opponentStatus: 'coding',
      elapsedSeconds: 0,
      targetOpponentSeconds: oppTargetSec,
      isLiveMultiplayer: false,
      summary: null,
    })
  }

  useEffect(() => {
    wsMessageHandlerRef.current = (msg: ArenaServerMessage) => {
      if (msg.type === 'room_waiting') {
        setArenaSearching(false)
        setArenaError(null)
        setWaitingRoom({ code: msg.roomCode, problemId: msg.problemId })
        return
      }

      if (msg.type === 'quick_match_queued') {
        setArenaSearching(true)
        setArenaError(null)
        return
      }

      if (msg.type === 'quick_match_fallback') {
        const pending = pendingLaunchConfigRef.current ?? {
          mode: 'quick',
          topic: 'all',
          difficulty: 'all',
        }
        launchSoloGhostMatch(pending)
        return
      }

      if (msg.type === 'match_started') {
        const picked = problemsById.get(msg.problemId) ?? problems[0]
        const pending = pendingLaunchConfigRef.current
        const launchMode: ArenaMode =
          pending?.mode === 'private' ? 'private' : 'quick'
        const oppTargetSec = computeBenchmarkOpponentSeconds(picked)
        const startedAtMs = msg.startedAtMs || Date.now()
        // Clear snapshot so a browser refresh during WS duel won't revive a stale ghost over a closed socket
        writeActiveArenaLocal(null)
        setWaitingRoom(null)
        setArenaSearching(false)
        setArenaError(null)
        setArenaMatch({
          problem: picked,
          mode: launchMode,
          roomCode: msg.roomCode,
          opponentName: msg.opponent.playerName || 'Challenger',
          startedAtMs,
          userPassed: 0,
          bestDurationMs: 0,
          opponentPassed: 0,
          opponentStatus: 'coding',
          elapsedSeconds: 0,
          targetOpponentSeconds: oppTargetSec,
          isLiveMultiplayer: true,
          opponentDisconnected: false,
          summary: null,
        })
        return
      }

      if (msg.type === 'opponent_update') {
        setArenaMatch((prev) => {
          if (!prev || !prev.isLiveMultiplayer || prev.roomCode !== msg.roomCode) return prev
          const nextSubmitted = msg.submittedScore
            ? {
                totalScore: msg.submittedScore.totalScore,
                runtimeMs: msg.submittedScore.runtimeMs,
                passed: msg.submittedScore.passed,
              }
            : prev.opponentSubmittedScore
          const nextOppPassed = Math.max(prev.opponentPassed, msg.passed)
          const nextSummary =
            prev.summary && msg.submittedScore
              ? {
                  ...prev.summary,
                  opponentScore: msg.submittedScore.totalScore,
                  opponentRuntimeMs: msg.submittedScore.runtimeMs,
                }
              : prev.summary
          return {
            ...prev,
            opponentPassed: nextOppPassed,
            opponentStatus: msg.status,
            opponentSubmittedScore: nextSubmitted,
            summary: nextSummary,
          }
        })
        return
      }

      if (msg.type === 'opponent_left') {
        setArenaMatch((prev) => {
          if (!prev || !prev.isLiveMultiplayer || prev.roomCode !== msg.roomCode) return prev
          return {
            ...prev,
            opponentDisconnected: true,
          }
        })
        return
      }

      if (msg.type === 'arena_error') {
        setArenaSearching(false)
        setWaitingRoom(null)
        setArenaError(msg.message)
      }
    }
  })

  const handlePlayerHandleChange = (name: string) => {
    setPlayerHandle(name)
    writePlayerHandle(name)
  }

  const handleCancelWaiting = () => {
    arenaSocketRef.current?.send({ type: 'leave_room' })
    setWaitingRoom(null)
    setArenaSearching(false)
    setArenaError(null)
  }

  const handleStartGhostFallback = () => {
    arenaSocketRef.current?.send({ type: 'leave_room' })
    const pending = pendingLaunchConfigRef.current ?? {
      mode: 'ghost',
      topic: 'all',
      difficulty: 'all',
    }
    launchSoloGhostMatch(pending, undefined, waitingRoom?.code)
  }

  const handleStartArenaMatch = (config: ArenaLaunchConfig) => {
    const cleanRoomCode = config.roomCode ? normalizeRoomCode(config.roomCode) : undefined
    const cleanConfig = { ...config, roomCode: cleanRoomCode }
    pendingLaunchConfigRef.current = cleanConfig
    setArenaError(null)

    if (config.mode === 'ghost') {
      launchSoloGhostMatch(cleanConfig)
      return
    }

    const displayName = playerHandle.trim() || 'Player'
    const playerId = playerIdRef.current

    if (config.mode === 'private') {
      const syncedProblem = pickArenaProblem(cleanConfig)
      if (wsStatus === 'disconnected' && !arenaSocketRef.current) {
        launchSoloGhostMatch(cleanConfig, syncedProblem, cleanRoomCode)
        return
      }
      if (wsStatus === 'disconnected') {
        // Offline / static hosting fallback: keep deterministic room code duel playable
        launchSoloGhostMatch(cleanConfig, syncedProblem, cleanRoomCode)
        return
      }
      if (config.privateAction === 'join') {
        arenaSocketRef.current?.send({
          type: 'join_room',
          roomCode: cleanRoomCode,
          problemId: syncedProblem.id,
          totalTests: syncedProblem.tests.length,
          playerId,
          playerName: displayName,
        })
      } else {
        arenaSocketRef.current?.send({
          type: 'create_room',
          roomCode: cleanRoomCode,
          problemId: syncedProblem.id,
          totalTests: syncedProblem.tests.length,
          playerId,
          playerName: displayName,
        })
      }
      return
    }

    // Quick match over live WebSocket, falling back to Ghost Duel if offline or unclaimed after 4s
    if (wsStatus === 'disconnected') {
      setArenaSearching(true)
      window.setTimeout(() => launchSoloGhostMatch(cleanConfig), 650)
      return
    }

    const matchingCandidates = problems.filter((p) => {
      if (config.topic !== 'all' && p.topic !== config.topic) return false
      if (config.difficulty !== 'all' && p.difficulty !== config.difficulty) return false
      return true
    })
    const pool = matchingCandidates.length > 0 ? matchingCandidates : problems
    const totalTestsById: Record<number, number> = {}
    for (const p of pool) {
      totalTestsById[p.id] = p.tests.length
    }

    setArenaSearching(true)
    arenaSocketRef.current?.send({
      type: 'quick_match',
      topic: config.topic,
      difficulty: config.difficulty,
      candidateProblemIds: pool.map((p) => p.id),
      totalTestsById,
      playerId,
      playerName: displayName,
    })
  }

  const finalizeArenaScore = (
    match: ArenaMatchState,
    passed: number,
    total: number,
    durationMs: number,
    source: string,
  ): ArenaMatchState => {
    const safeTotal = Math.max(1, total)
    const elapsedSec = Math.max(1, Math.floor((Date.now() - match.startedAtMs) / 1000))
    const correctnessScore = Math.round((passed / safeTotal) * 50)
    const parSeconds = match.targetOpponentSeconds
    const speedRatio = Math.max(0, Math.min(1, 1 - elapsedSec / (parSeconds * 1.8)))
    const speedScore =
      passed === 0 ? 0 : Math.max(6, Math.min(25, Math.round((10 + speedRatio * 15) * (passed / safeTotal))))
    const effectiveDuration = durationMs > 0 ? durationMs : safeTotal * 35
    const efficiencyScore = estimateEfficiencyScore(
      source,
      effectiveDuration,
      passed,
      safeTotal,
      match.problem.language,
    )
    const totalScore = correctnessScore + speedScore + efficiencyScore

    let effectiveOppPassed = match.opponentPassed
    let opponentScore = 0
    let oppRuntimeMs = 0

    if (match.isLiveMultiplayer) {
      effectiveOppPassed = Math.max(
        match.opponentPassed,
        match.opponentSubmittedScore?.passed ?? 0,
      )
      if (match.opponentSubmittedScore) {
        opponentScore = match.opponentSubmittedScore.totalScore
        oppRuntimeMs = match.opponentSubmittedScore.runtimeMs
      } else {
        const oppCorrectness = Math.round((effectiveOppPassed / safeTotal) * 50)
        const oppSpeed =
          effectiveOppPassed === 0 ? 0 : Math.round(14 * (effectiveOppPassed / safeTotal))
        const oppEff =
          effectiveOppPassed === 0 ? 0 : Math.round(16 * (effectiveOppPassed / safeTotal))
        opponentScore = oppCorrectness + oppSpeed + oppEff
        oppRuntimeMs =
          effectiveOppPassed > 0 ? Math.max(10, Math.round(18 + (match.problem.id % 14))) : 0
      }
    } else {
      const { oppPassed } = computeOpponentProgress(
        elapsedSec,
        match.targetOpponentSeconds,
        safeTotal,
      )
      effectiveOppPassed = Math.max(match.opponentPassed, oppPassed)
      const oppCorrectness = Math.round((effectiveOppPassed / safeTotal) * 50)
      const oppComplete = effectiveOppPassed >= safeTotal
      const oppSpeed = oppComplete ? 19 : Math.round(14 * (effectiveOppPassed / safeTotal))
      const oppEff = oppComplete ? 21 : Math.round(16 * (effectiveOppPassed / safeTotal))
      opponentScore = oppCorrectness + oppSpeed + oppEff
      oppRuntimeMs = Math.max(10, Math.round(18 + (match.problem.id % 14)))
    }

    const won = passed > 0 && totalScore >= opponentScore
    const eloDelta = won ? 18 : totalScore === opponentScore && passed > 0 ? 2 : -12
    const userRuntimeMs = passed > 0 ? Math.max(6, Math.round(effectiveDuration / safeTotal)) : 0

    const nextElo = Math.max(800, arenaElo + eloDelta)
    setArenaElo(nextElo)
    writeArenaEloLocal(nextElo)

    const record: ArenaMatchRecord = {
      id: `${match.problem.id}-${Date.now()}`,
      playedAt: new Date().toISOString(),
      mode: match.mode,
      roomCode: match.roomCode,
      problemId: match.problem.id,
      problemTitle: match.problem.title,
      topic: match.problem.topic,
      difficulty: match.problem.difficulty,
      opponentName: match.opponentName,
      passed,
      total: safeTotal,
      totalScore,
      opponentScore,
      eloDelta,
      eloAfter: nextElo,
      elapsedSeconds: elapsedSec,
      won,
    }
    setArenaHistory(appendArenaHistoryLocal(record))
    writeActiveArenaLocal(null)

    return {
      ...match,
      elapsedSeconds: elapsedSec,
      userPassed: passed,
      opponentPassed: effectiveOppPassed,
      summary: {
        passed,
        total: safeTotal,
        correctnessScore,
        speedScore,
        efficiencyScore,
        totalScore,
        opponentScore,
        eloDelta,
        userRuntimeMs,
        opponentRuntimeMs: oppRuntimeMs,
        userMemoryMb: 36.4 + (match.problem.id % 5) * 1.1,
        opponentMemoryMb: 39.8 + (match.problem.id % 4) * 1.4,
        won,
      },
    }
  }

  const sendLiveMatchProgress = (
    match: ArenaMatchState,
    passed: number,
    total: number,
    status: 'coding' | 'testing' | 'submitted',
    durationMs: number,
    summary?: ArenaMatchSummary | null,
  ) => {
    if (!match.isLiveMultiplayer || !match.roomCode) return
    arenaSocketRef.current?.send({
      type: 'progress',
      roomCode: match.roomCode,
      passed,
      total,
      status,
      durationMs,
      ...(summary
        ? {
            correctnessScore: summary.correctnessScore,
            speedScore: summary.speedScore,
            efficiencyScore: summary.efficiencyScore,
            totalScore: summary.totalScore,
            runtimeMs: summary.userRuntimeMs,
          }
        : {}),
    })
  }

  const handleArenaCheckComplete = (stats: {
    passed: number
    total: number
    durationMs: number
    source: string
  }) => {
    if (!arenaMatch || arenaMatch.summary) return
    const nextUserPassed = Math.max(arenaMatch.userPassed, stats.passed)
    const nextDuration = stats.durationMs
    if (stats.passed < stats.total) {
      sendLiveMatchProgress(
        arenaMatch,
        nextUserPassed,
        stats.total,
        nextUserPassed > 0 ? 'testing' : 'coding',
        nextDuration,
      )
      if (!arenaMatch.isLiveMultiplayer) {
        writeActiveArenaLocal({
          problemId: arenaMatch.problem.id,
          mode: arenaMatch.mode,
          roomCode: arenaMatch.roomCode,
          opponentName: arenaMatch.opponentName,
          startedAtMs: arenaMatch.startedAtMs,
          targetOpponentSeconds: arenaMatch.targetOpponentSeconds,
          userPassed: nextUserPassed,
          bestDurationMs: nextDuration,
        })
      }
      setArenaMatch((prev) =>
        prev && !prev.summary
          ? {
              ...prev,
              userPassed: Math.max(prev.userPassed, stats.passed),
              bestDurationMs: nextDuration,
            }
          : prev,
      )
      return
    }
    const finished = finalizeArenaScore(
      arenaMatch,
      stats.passed,
      stats.total,
      stats.durationMs,
      stats.source,
    )
    sendLiveMatchProgress(
      arenaMatch,
      stats.passed,
      stats.total,
      'submitted',
      stats.durationMs,
      finished.summary,
    )
    setArenaMatch(finished)
  }

  const handleFinishArenaEarly = () => {
    if (!arenaMatch || arenaMatch.summary) return
    const currentSource = readDraftLocal(arenaMatch.problem.id, arenaMatch.problem.starterCode)
    const finished = finalizeArenaScore(
      arenaMatch,
      arenaMatch.userPassed,
      arenaMatch.problem.tests.length,
      arenaMatch.bestDurationMs,
      currentSource,
    )
    sendLiveMatchProgress(
      arenaMatch,
      arenaMatch.userPassed,
      arenaMatch.problem.tests.length,
      'submitted',
      arenaMatch.bestDurationMs,
      finished.summary,
    )
    setArenaMatch(finished)
  }

  const handleExitArenaMatch = () => {
    arenaSocketRef.current?.send({ type: 'leave_room' })
    writeActiveArenaLocal(null)
    setWaitingRoom(null)
    setArenaSearching(false)
    setArenaMatch(null)
  }

  // Active 1v1 Arena Match view wrapping live ProblemWorkspace
  if (arenaMatch) {
    return (
      <ProblemWorkspace
        key={`arena-${arenaMatch.problem.id}`}
        problem={arenaMatch.problem}
        problemsById={problemsById}
        solvedIds={solvedIds}
        arenaTopSlot={
          <ArenaMatchHUD
            mode={arenaMatch.mode}
            opponentName={arenaMatch.opponentName}
            roomCode={arenaMatch.roomCode}
            isLiveMultiplayer={arenaMatch.isLiveMultiplayer}
            opponentDisconnected={arenaMatch.opponentDisconnected}
            userPassed={arenaMatch.userPassed}
            userTotal={arenaMatch.problem.tests.length}
            opponentPassed={arenaMatch.opponentPassed}
            opponentStatus={arenaMatch.opponentStatus}
            elapsedSeconds={arenaMatch.elapsedSeconds}
            summary={arenaMatch.summary}
            onFinishEarly={handleFinishArenaEarly}
            onLeave={handleExitArenaMatch}
            onRematch={() => {
              arenaSocketRef.current?.send({ type: 'leave_room' })
              const mode = arenaMatch.mode
              const topic = arenaMatch.problem.topic
              const difficulty = arenaMatch.problem.difficulty
              writeActiveArenaLocal(null)
              setArenaMatch(null)
              handleStartArenaMatch({ mode, topic, difficulty })
            }}
          />
        }
        onBack={handleExitArenaMatch}
        onOpenProblem={(id) => {
          writeActiveArenaLocal(null)
          setArenaMatch(null)
          setActiveProblemId(id)
        }}
        onToggleSolved={handleToggleSolved}
        onNoteChange={handleNoteChange}
        onCheckComplete={handleArenaCheckComplete}
      />
    )
  }

  // Standard Solo Workspace view
  if (activeProblem) {
    return (
      <ProblemWorkspace
        key={activeProblem.id}
        problem={activeProblem}
        problemsById={problemsById}
        solvedIds={solvedIds}
        onBack={() => setActiveProblemId(null)}
        onOpenProblem={(id) => setActiveProblemId(id)}
        onToggleSolved={handleToggleSolved}
        onNoteChange={handleNoteChange}
      />
    )
  }

  const solvedCount = solvedIds.filter((id) => problemsById.has(id)).length
  const totalCount = problems.length
  const solvedPct = totalCount > 0 ? Math.round((solvedCount / totalCount) * 100) : 0
  const debuggingCount = problems.filter(isDebuggingProblem).length

  return (
    <div className="library-shell">
      <header className="library-topbar">
        <div className="topbar-inner">
          <div className="topbar-left">
            <button
              type="button"
              className="brand-lockup-btn"
              onClick={() => setActiveNav('catalog')}
            >
              <svg
                width="30"
                height="30"
                viewBox="0 0 28 28"
                fill="none"
                className="brand-logo-svg"
                aria-hidden="true"
              >
                <rect
                  x="1.5"
                  y="1.5"
                  width="25"
                  height="25"
                  rx="6.5"
                  fill="#ffffff"
                  stroke="#E2E8F0"
                  strokeWidth="1.25"
                />
                <path
                  d="M6.5 18.8L9.5 8.7M21.5 18.8L18.5 8.7"
                  stroke="#CBD5E1"
                  strokeWidth="1.15"
                  strokeLinecap="round"
                />
                <path
                  d="M14 15.4L21.5 18.8L14 22.2L6.5 18.8Z"
                  fill="#FFFFFF"
                  stroke="#0F172A"
                  strokeWidth="1.5"
                  strokeLinejoin="round"
                />
                <path
                  d="M14 10.9L20.1 13.7L14 16.5L7.9 13.7Z"
                  fill="#ECFDF5"
                  stroke="#059669"
                  strokeWidth="1.5"
                  strokeLinejoin="round"
                />
                <path
                  d="M14 6.6L18.5 8.7L14 10.8L9.5 8.7Z"
                  fill="#FFFFFF"
                  stroke="#0F172A"
                  strokeWidth="1.55"
                  strokeLinejoin="round"
                />
                <circle cx="14" cy="8.7" r="1.9" fill="#10B981" />
              </svg>
              <div className="brand-text">
                <span className="brand-title">TensorSpire</span>
                <span className="brand-subtitle">Python &amp; SQLite drills</span>
              </div>
            </button>

            <nav className="primary-nav" aria-label="Main sections">
              <button
                type="button"
                className={`primary-nav-tab ${activeNav === 'catalog' ? 'is-active' : ''}`}
                onClick={() => setActiveNav('catalog')}
              >
                <BookOpen size={14} strokeWidth={2} aria-hidden="true" />
                <span>Catalog</span>
              </button>
              <button
                type="button"
                className={`primary-nav-tab ${activeNav === 'tracks' ? 'is-active' : ''}`}
                onClick={() => setActiveNav('tracks')}
              >
                <Compass size={14} strokeWidth={2} aria-hidden="true" />
                <span>Study Tracks</span>
              </button>
              <button
                type="button"
                className={`primary-nav-tab ${activeNav === 'arena' ? 'is-active' : ''}`}
                onClick={() => setActiveNav('arena')}
              >
                <Swords size={14} strokeWidth={2} aria-hidden="true" />
                <span>1v1 Arena</span>
              </button>
              <button
                type="button"
                className={`primary-nav-tab ${activeNav === 'progress' ? 'is-active' : ''}`}
                onClick={() => setActiveNav('progress')}
              >
                <BarChart2 size={14} strokeWidth={2} aria-hidden="true" />
                <span>Progress</span>
              </button>
            </nav>
          </div>

          <div className="topbar-right">
            <div className="header-search-wrap">
              <Search size={14} strokeWidth={1.85} className="header-search-icon" aria-hidden="true" />
              <input
                ref={searchInputRef}
                type="text"
                className="header-search-input"
                value={searchQuery}
                onChange={(e) => {
                  setSearchQuery(e.target.value)
                  setCurrentPage(1)
                  if (activeNav !== 'catalog') setActiveNav('catalog')
                }}
                placeholder="Search drills or #ID…"
                aria-label="Search drills"
              />
              {searchQuery.length > 0 ? (
                <button
                  type="button"
                  className="search-clear-btn"
                  aria-label="Clear search"
                  onClick={() => {
                    setSearchQuery('')
                    setCurrentPage(1)
                    searchInputRef.current?.focus()
                  }}
                >
                  <X size={13} strokeWidth={2} />
                </button>
              ) : (
                <kbd className="search-kbd" aria-hidden="true">
                  ⌘K
                </kbd>
              )}
            </div>

            {authUser ? (
              <div className="auth-user-pill" title={`Cloud sync active (${authUser.email ?? 'Signed in'})`}>
                <span className="auth-cloud-dot" aria-hidden="true" />
                <span className="auth-user-label">
                  {(authUser.email ?? 'Account').split('@')[0]}
                </span>
                <button
                  type="button"
                  className="auth-signout-btn"
                  title="Sign out"
                  aria-label="Sign out"
                  onClick={() => {
                    setActiveSupabaseUserId(null)
                    void supabase?.auth.signOut()
                  }}
                >
                  <LogOut size={13} strokeWidth={2} />
                </button>
              </div>
            ) : (
              <button
                type="button"
                className="btn-secondary header-auth-btn"
                onClick={() => setAuthModalOpen(true)}
              >
                <Cloud size={13} strokeWidth={2} aria-hidden="true" />
                <span>Sign in</span>
              </button>
            )}

            {nextRecommendedProblem && (
              <button
                type="button"
                className="btn-primary header-cta"
                onClick={() => setActiveProblemId(nextRecommendedProblem.id)}
              >
                {solvedCount === 0
                  ? `Start #${nextRecommendedProblem.id}`
                  : `Continue #${nextRecommendedProblem.id}`}
              </button>
            )}
          </div>
        </div>
      </header>

      <main className="library-main">
        {activeNav === 'catalog' && (
          <>
            <DailyStreakBanner
              dailyProblem={dailyProblem}
              isDailySolved={solvedSet.has(dailyProblem.id)}
              streakDays={activitySummary.streakDays}
              activeDaysCount={activitySummary.activeDaysCount}
              solvedTotal={solvedCount}
              totalProblems={totalCount}
              heatmapCells={activitySummary.cells}
              onSolveDaily={(id) => setActiveProblemId(id)}
            />

            <section className="topic-chip-strip-wrap" aria-label="Collections and topic filters">
              <div className="topic-chip-strip">
                <button
                  type="button"
                  className={`topic-filter-chip ${collectionFilter === 'all' ? 'is-active' : ''}`}
                  onClick={() => {
                    setCollectionFilter('all')
                    setCurrentPage(1)
                  }}
                >
                  <span>All Topics</span>
                  <span className="chip-count mono-num">{totalCount}</span>
                </button>

                <button
                  type="button"
                  className={`topic-filter-chip is-debug-chip ${collectionFilter === 'debugging' ? 'is-active' : ''}`}
                  onClick={() => {
                    setCollectionFilter((prev) => (prev === 'debugging' ? 'all' : 'debugging'))
                    setCurrentPage(1)
                  }}
                >
                  <Bug size={12} strokeWidth={2.1} aria-hidden="true" />
                  <span>Debugging Lab</span>
                  <span className="chip-count mono-num">{debuggingCount}</span>
                </button>

                {topicStats.map(([topic, stat]) => {
                  const key: CollectionFilter = `topic:${topic}`
                  const isActive = collectionFilter === key
                  return (
                    <button
                      key={topic}
                      type="button"
                      className={`topic-filter-chip ${isActive ? 'is-active' : ''}`}
                      onClick={() => {
                        setCollectionFilter((prev) => (prev === key ? 'all' : key))
                        setCurrentPage(1)
                      }}
                    >
                      <span>{topic}</span>
                      <span className="chip-count mono-num">{stat.total}</span>
                    </button>
                  )
                })}
              </div>
            </section>

            <section className="catalog-card-shell" aria-label="Problem bank">
              <div className="sticky-filter-toolbar">
                <div className="toolbar-left">
                  <div className="segmented-control" role="group" aria-label="Filter by language">
                    <button
                      type="button"
                      className={`seg-btn ${languageFilter === 'all' ? 'is-active' : ''}`}
                      onClick={() => {
                        setLanguageFilter('all')
                        setCurrentPage(1)
                      }}
                    >
                      All
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${languageFilter === 'python' ? 'is-active' : ''}`}
                      onClick={() => {
                        setLanguageFilter('python')
                        setCurrentPage(1)
                      }}
                    >
                      Py
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${languageFilter === 'sql' ? 'is-active' : ''}`}
                      onClick={() => {
                        setLanguageFilter('sql')
                        setCurrentPage(1)
                      }}
                    >
                      SQL
                    </button>
                  </div>

                  <span className="toolbar-meta-count mono-num">
                    <strong>{filteredProblems.length}</strong> match{filteredProblems.length === 1 ? '' : 'es'}
                    <span className="toolbar-checks-cap">
                      &middot; {TOTAL_LOCAL_CHECKS.toLocaleString()} checks
                    </span>
                  </span>
                </div>

                <div className="toolbar-right">
                  <select
                    className="filter-select"
                    value={difficultyFilter}
                    onChange={(e) => {
                      setDifficultyFilter(e.target.value as 'all' | Difficulty)
                      setCurrentPage(1)
                    }}
                    aria-label="Filter by level"
                  >
                    <option value="all">Level: All</option>
                    <option value="Easy">Easy</option>
                    <option value="Medium">Medium</option>
                    <option value="Hard">Hard</option>
                  </select>

                  <select
                    className="filter-select"
                    value={statusFilter}
                    onChange={(e) => {
                      setStatusFilter(e.target.value as StatusFilter)
                      setCurrentPage(1)
                    }}
                    aria-label="Filter by status"
                  >
                    <option value="all">Status: All</option>
                    <option value="todo">Todo</option>
                    <option value="solved">Solved</option>
                    <option value="noted">With notes ({notedIds.length})</option>
                  </select>

                  <select
                    className="filter-select"
                    value={sortBy}
                    onChange={(e) => {
                      setSortBy(e.target.value as SortOption)
                      setCurrentPage(1)
                    }}
                    aria-label="Sort problems"
                  >
                    <option value="id">{activeTrack ? 'Sort: Track' : 'Sort: ID'}</option>
                    <option value="difficulty">Difficulty</option>
                    <option value="time">Est. time</option>
                  </select>

                  <div className="view-toggle-group" role="group" aria-label="Layout view mode">
                    <button
                      type="button"
                      className={`view-toggle-btn ${viewMode === 'list' ? 'is-active' : ''}`}
                      onClick={() => setViewMode('list')}
                      title="List View"
                      aria-label="List View"
                    >
                      <LayoutList size={15} strokeWidth={2} />
                    </button>
                    <button
                      type="button"
                      className={`view-toggle-btn ${viewMode === 'grid' ? 'is-active' : ''}`}
                      onClick={() => setViewMode('grid')}
                      title="Card Grid View"
                      aria-label="Card Grid View"
                    >
                      <LayoutGrid size={15} strokeWidth={2} />
                    </button>
                  </div>
                </div>
              </div>

              {activeFilterChips.length > 0 && (
                <div className="active-chips-bar">
                  {activeFilterChips.map((chip) => (
                    <button
                      key={chip.key}
                      type="button"
                      className="active-filter-chip"
                      onClick={chip.clear}
                    >
                      <span>{chip.label}</span>
                      <X size={11} strokeWidth={2.2} aria-hidden="true" />
                    </button>
                  ))}
                  <button type="button" className="btn-link-subtle" onClick={resetAllFilters}>
                    Clear all
                  </button>
                </div>
              )}

              {paginatedProblems.length === 0 ? (
                <div className="empty-issue-state">
                  <p>No problems match the current filters.</p>
                  <button type="button" className="btn-secondary" onClick={resetAllFilters}>
                    Reset all filters
                  </button>
                </div>
              ) : viewMode === 'list' ? (
                <div className="issue-surface">
                  <ul className="issue-list" aria-label="Filtered problems">
                    {paginatedProblems.map((problem, idx) => {
                      const isSolved = solvedSet.has(problem.id)
                      const hasNote = notedSet.has(problem.id)
                      const isDebug = isDebuggingProblem(problem)
                      const isNextRecommended =
                        nextRecommendedProblem?.id === problem.id && !isSolved
                      const isFocused = idx === focusedRowIndex

                      return (
                        <li
                          key={problem.id}
                          className={`issue-row ${isSolved ? 'is-solved' : ''} ${
                            isNextRecommended ? 'is-recommended' : ''
                          } ${isFocused ? 'is-key-focused' : ''}`}
                          onClick={() => setActiveProblemId(problem.id)}
                        >
                          <span
                            className={`issue-status ${isSolved ? 'is-solved' : ''}`}
                            title={isSolved ? 'Solved' : isNextRecommended ? 'Recommended next' : 'Todo'}
                          >
                            {isSolved ? <CheckCircle2 size={15} strokeWidth={2.2} /> : '○'}
                          </span>

                          <span className="issue-id mono-num">#{problem.id}</span>

                          <div className="issue-main">
                            <div className="issue-title-line">
                              <button
                                type="button"
                                className="issue-open-btn"
                                onClick={(e) => {
                                  e.stopPropagation()
                                  setActiveProblemId(problem.id)
                                }}
                              >
                                <span className="issue-title">{problem.title}</span>
                              </button>
                              {isDebug && (
                                <span className="debug-badge">
                                  <Bug size={11} strokeWidth={2.2} aria-hidden="true" />
                                  Debug
                                </span>
                              )}
                              {hasNote && <span className="note-badge">Note</span>}
                            </div>
                            <p className="issue-subtitle">{problem.learningGoal}</p>
                          </div>

                          <span className="issue-topic-pill">{problem.topic}</span>

                          <span className={`issue-lang ${problem.language === 'sql' ? 'is-sql' : 'is-py'}`}>
                            {problem.language === 'sql' ? 'SQL' : 'PY'}
                          </span>

                          <span className={`issue-diff-badge is-${problem.difficulty.toLowerCase()}`}>
                            <span
                              className={`diff-dot diff-dot-${problem.difficulty.toLowerCase()}`}
                              aria-hidden="true"
                            />
                            {problem.difficulty}
                          </span>

                          <span className="issue-meta mono-num">
                            {formatCompactTime(problem.time)} &middot; {problem.tests.length} checks
                          </span>

                          <span className="issue-arrow" aria-hidden="true">
                            &rarr;
                          </span>
                        </li>
                      )
                    })}
                  </ul>
                </div>
              ) : (
                <div className="problem-card-grid" aria-label="Filtered problems grid">
                  {paginatedProblems.map((problem, idx) => {
                    const isSolved = solvedSet.has(problem.id)
                    const isDebug = isDebuggingProblem(problem)
                    const isFocused = idx === focusedRowIndex

                    return (
                      <article
                        key={problem.id}
                        className={`problem-grid-card ${isSolved ? 'is-solved' : ''} ${
                          isFocused ? 'is-key-focused' : ''
                        }`}
                        onClick={() => setActiveProblemId(problem.id)}
                      >
                        <div className="grid-card-top">
                          <div className="grid-card-thumb-row">
                            <TopicThumbnail topic={problem.topic} size={34} />
                            <div>
                              <div className="grid-card-id-row">
                                <span className="mono-num grid-card-id">#{problem.id}</span>
                                <span className={`issue-lang ${problem.language === 'sql' ? 'is-sql' : 'is-py'}`}>
                                  {problem.language === 'sql' ? 'SQL' : 'PY'}
                                </span>
                              </div>
                              <span className="grid-card-topic">{problem.topic}</span>
                            </div>
                          </div>

                          <span className={`issue-diff-badge is-${problem.difficulty.toLowerCase()}`}>
                            <span
                              className={`diff-dot diff-dot-${problem.difficulty.toLowerCase()}`}
                              aria-hidden="true"
                            />
                            {problem.difficulty}
                          </span>
                        </div>

                        <div className="grid-card-body">
                          <h3 className="grid-card-title">{problem.title}</h3>
                          <p className="grid-card-goal">{problem.learningGoal}</p>
                        </div>

                        <div className="grid-card-footer">
                          <div className="grid-card-badges">
                            {isSolved && (
                              <span className="solved-card-pill">
                                <CheckCircle2 size={12} strokeWidth={2.2} />
                                Solved
                              </span>
                            )}
                            {isDebug && (
                              <span className="debug-badge">
                                <Bug size={11} strokeWidth={2.2} />
                                Debug
                              </span>
                            )}
                          </div>

                          <span className="grid-card-meta mono-num">
                            {formatCompactTime(problem.time)} &middot; {problem.tests.length} checks
                          </span>
                        </div>
                      </article>
                    )
                  })}
                </div>
              )}

              <Pagination
                currentPage={safePage}
                totalItems={filteredProblems.length}
                pageSize={pageSize}
                onPageChange={(page) => {
                  setCurrentPage(page)
                  setFocusedRowIndex(-1)
                }}
                onPageSizeChange={(size) => {
                  setPageSize(size)
                  setCurrentPage(1)
                  setFocusedRowIndex(-1)
                }}
              />

              <div className="keyboard-legend">
                <span>
                  Shortcuts: <kbd>N</kbd>/<kbd>P</kbd> next/prev page &middot; <kbd>J</kbd>/
                  <kbd>K</kbd> highlight &middot; <kbd>Enter</kbd> open &middot; <kbd>⌘K</kbd> search
                </span>
              </div>
            </section>
          </>
        )}

        {activeNav === 'tracks' && (
          <section className="tracks-view" aria-label="Structured study tracks">
            <div className="view-section-head">
              <div>
                <h1 className="page-title">Structured Study Tracks</h1>
                <p className="page-subtitle">
                  Four curated learning paths covering all 144 drills with progressive mastery tracking.
                </p>
              </div>
            </div>

            <div className="tracks-grid">
              {learningTracks.map((track) => {
                const trackSolved = track.problemIds.filter((id) => solvedSet.has(id)).length
                const trackNextId =
                  track.problemIds.find((id) => !solvedSet.has(id)) ?? track.problemIds[0]
                return (
                  <TrackCard
                    key={track.id}
                    track={track}
                    solvedCount={trackSolved}
                    totalCount={track.problemIds.length}
                    nextProblemId={trackNextId}
                    isSelected={selectedTrackId === track.id}
                    onToggleFilter={() => {
                      setSelectedTrackId((prev) => (prev === track.id ? null : track.id))
                      setCurrentPage(1)
                      setActiveNav('catalog')
                    }}
                    onResumeProblem={(id) => setActiveProblemId(id)}
                  />
                )
              })}
            </div>
          </section>
        )}

        {activeNav === 'arena' && (
          <ArenaLobby
            problems={problems}
            topics={TOPIC_ORDER}
            userElo={arenaElo}
            matchHistory={arenaHistory}
            isSearching={arenaSearching}
            wsStatus={wsStatus}
            playerHandle={playerHandle}
            onPlayerHandleChange={handlePlayerHandleChange}
            waitingRoom={waitingRoom}
            arenaError={arenaError}
            onCancelWaiting={handleCancelWaiting}
            onStartGhostFallback={handleStartGhostFallback}
            onStartMatch={handleStartArenaMatch}
            onOpenProblem={(id) => setActiveProblemId(id)}
          />
        )}

        {activeNav === 'progress' && (
          <section className="progress-view" aria-label="Personal mastery progress">
            <div className="view-section-head">
              <div>
                <h1 className="page-title">Mastery &amp; Practice Analytics</h1>
                <p className="page-subtitle">
                  Saved automatically in browser storage and synced to local workspace storage.
                </p>
              </div>
            </div>

            <div className="progress-summary-grid">
              <div className="progress-stat-card">
                <span className="progress-stat-label">Catalog Completion</span>
                <div className="progress-big-num mono-num">
                  <strong>{solvedCount}</strong>
                  <span>/ {totalCount}</span>
                </div>
                <div className="progress-bar-track">
                  <div className="progress-bar-fill is-emerald" style={{ width: `${solvedPct}%` }} />
                </div>
                <span className="progress-stat-foot mono-num">{solvedPct}% solved overall</span>
              </div>

              <div className="progress-stat-card">
                <span className="progress-stat-label">Difficulty Split</span>
                <div className="diff-breakdown-list">
                  {(['Easy', 'Medium', 'Hard'] as const).map((level) => {
                    const stat = difficultyStats[level]
                    const pct = stat.total > 0 ? Math.round((stat.solved / stat.total) * 100) : 0
                    return (
                      <div key={level} className="diff-breakdown-row">
                        <span className={`issue-diff-badge is-${level.toLowerCase()}`}>{level}</span>
                        <div className="diff-breakdown-bar">
                          <div
                            className={`diff-breakdown-fill is-${level.toLowerCase()}`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <span className="mono-num diff-breakdown-count">
                          {stat.solved}/{stat.total}
                        </span>
                      </div>
                    )
                  })}
                </div>
              </div>

              <div className="progress-stat-card">
                <span className="progress-stat-label">Streak &amp; Arena Rating</span>
                <div className="streak-elo-dual">
                  <div className="dual-metric-box">
                    <Flame size={16} className="streak-flame-inline" />
                    <div>
                      <strong className="mono-num">{activitySummary.streakDays}d</strong>
                      <span>Streak</span>
                    </div>
                  </div>
                  <div className="dual-metric-box">
                    <Swords size={16} className="arena-sword-inline" />
                    <div>
                      <strong className="mono-num">{arenaElo}</strong>
                      <span>Arena ELO</span>
                    </div>
                  </div>
                </div>
                <span className="progress-stat-foot mono-num">
                  {activitySummary.activeDaysCount} active days in last 90 days
                </span>
              </div>
            </div>

            <div className="progress-section-card">
              <div className="progress-card-head">
                <h2>90-Day Practice Activity</h2>
                <span className="mono-num section-note">
                  {activitySummary.activeDaysCount} active days
                </span>
              </div>
              <div className="heatmap-grid-90 is-wide">
                {activitySummary.cells.map((cell) => (
                  <span
                    key={cell.date}
                    className={`heatmap-cell level-${cell.level}`}
                    title={`${cell.date}: ${cell.count} solved`}
                  />
                ))}
              </div>
            </div>

            <div className="progress-section-card">
              <div className="progress-card-head">
                <h2>Topic Mastery</h2>
              </div>
              <div className="topic-mastery-grid">
                {topicStats.map(([topic, stat]) => {
                  const pct = stat.total > 0 ? Math.round((stat.solved / stat.total) * 100) : 0
                  return (
                    <button
                      key={topic}
                      type="button"
                      className="topic-mastery-item"
                      onClick={() => {
                        setCollectionFilter(`topic:${topic}`)
                        setCurrentPage(1)
                        setActiveNav('catalog')
                      }}
                    >
                      <div className="topic-mastery-top">
                        <TopicThumbnail topic={topic} size={30} />
                        <div className="topic-mastery-info">
                          <strong>{topic}</strong>
                          <span className="mono-num">
                            {stat.solved}/{stat.total} ({pct}%)
                          </span>
                        </div>
                      </div>
                      <div className="progress-bar-track">
                        <div
                          className="progress-bar-fill is-emerald"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </button>
                  )
                })}
              </div>
            </div>

            {notedIds.length > 0 && (
              <div className="progress-section-card">
                <div className="progress-card-head">
                  <h2>Saved Study Notes ({notedIds.length})</h2>
                </div>
                <div className="saved-notes-list">
                  {notedIds.map((pid) => {
                    const prob = problemsById.get(pid)
                    if (!prob) return null
                    const snippet = readNoteLocal(pid).trim().slice(0, 140)
                    return (
                      <button
                        key={pid}
                        type="button"
                        className="saved-note-row"
                        onClick={() => setActiveProblemId(pid)}
                      >
                        <span className="mono-num issue-id">#{prob.id}</span>
                        <div className="saved-note-body">
                          <strong>{prob.title}</strong>
                          <p>{snippet}</p>
                        </div>
                        <span className="issue-arrow">&rarr;</span>
                      </button>
                    )
                  })}
                </div>
              </div>
            )}
          </section>
        )}
      </main>

      <AuthModal isOpen={authModalOpen} onClose={() => setAuthModalOpen(false)} />
    </div>
  )
}

export default App
