import {
  AlertCircle,
  Check,
  Copy,
  History,
  Lock,
  LogIn,
  Radio,
  RefreshCw,
  Shield,
  Swords,
  Users,
  WifiOff,
  X,
  Zap,
} from 'lucide-react'
import { useMemo, useState } from 'react'
import type { Difficulty, Problem } from '../problems'
import type { ArenaMatchRecord } from '../progressStore'
import {
  generateRoomCodeForFilter,
  normalizeRoomCode,
  resolveProblemFromRoomCode,
} from './arenaUtils'
import type { WsConnectionStatus } from './arenaWsClient'

export type ArenaMode = 'quick' | 'ghost' | 'private'
export type PrivateSubMode = 'create' | 'join'

export type ArenaLaunchConfig = {
  mode: ArenaMode
  topic: string
  difficulty: 'all' | Difficulty
  roomCode?: string
  privateAction?: PrivateSubMode
}

type ArenaLobbyProps = {
  problems: Problem[]
  topics: string[]
  userElo: number
  matchHistory: ArenaMatchRecord[]
  isSearching: boolean
  wsStatus: WsConnectionStatus
  playerHandle: string
  onPlayerHandleChange: (name: string) => void
  waitingRoom: { code: string; problemId: number } | null
  arenaError: string | null
  onCancelWaiting: () => void
  onStartGhostFallback: () => void
  onStartMatch: (config: ArenaLaunchConfig) => void
  onOpenProblem: (id: number) => void
}

function formatMatchDate(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return '—'
  const now = new Date()
  const timeStr = date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
  if (
    date.getFullYear() === now.getFullYear() &&
    date.getMonth() === now.getMonth() &&
    date.getDate() === now.getDate()
  ) {
    return `Today · ${timeStr}`
  }
  const dayStr = date.toLocaleDateString([], { month: 'short', day: 'numeric' })
  return `${dayStr} · ${timeStr}`
}

export function ArenaLobby({
  problems,
  topics,
  userElo,
  matchHistory,
  isSearching,
  wsStatus,
  playerHandle,
  onPlayerHandleChange,
  waitingRoom,
  arenaError,
  onCancelWaiting,
  onStartGhostFallback,
  onStartMatch,
  onOpenProblem,
}: ArenaLobbyProps) {
  const [mode, setMode] = useState<ArenaMode>('ghost')
  const [topic, setTopic] = useState<string>('all')
  const [difficulty, setDifficulty] = useState<'all' | Difficulty>('Medium')
  const [createdRoomCode, setCreatedRoomCode] = useState<string>(() =>
    generateRoomCodeForFilter(problems, 'all', 'Medium'),
  )
  const [joinCodeInput, setJoinCodeInput] = useState<string>('')
  const [copiedRoom, setCopiedRoom] = useState<boolean>(false)
  const [copiedWaiting, setCopiedWaiting] = useState<boolean>(false)

  const matchingPool = useMemo(
    () =>
      problems.filter(
        (p) =>
          (topic === 'all' || p.topic === topic) &&
          (difficulty === 'all' || p.difficulty === difficulty),
      ),
    [difficulty, problems, topic],
  )

  const handleFilterUpdate = (nextTopic: string, nextDiff: 'all' | Difficulty) => {
    setTopic(nextTopic)
    setDifficulty(nextDiff)
    setCreatedRoomCode(generateRoomCodeForFilter(problems, nextTopic, nextDiff))
  }

  const normalizedJoinCode = normalizeRoomCode(joinCodeInput)
  const isJoinCodeValid = normalizedJoinCode.length >= 2
  const joinMatchedProblem = useMemo(() => {
    if (!isJoinCodeValid) return null
    return resolveProblemFromRoomCode(normalizedJoinCode, problems)
  }, [isJoinCodeValid, normalizedJoinCode, problems])

  const createdMatchedProblem = useMemo(
    () => resolveProblemFromRoomCode(createdRoomCode, problems),
    [createdRoomCode, problems],
  )

  const handleCopyRoom = async () => {
    try {
      await navigator.clipboard.writeText(createdRoomCode)
      setCopiedRoom(true)
      window.setTimeout(() => setCopiedRoom(false), 1600)
    } catch {
      // Clipboard unavailable; ignore cleanly.
    }
  }

  const handleCopyWaitingCode = async (code: string) => {
    try {
      await navigator.clipboard.writeText(code)
      setCopiedWaiting(true)
      window.setTimeout(() => setCopiedWaiting(false), 1600)
    } catch {
      // Clipboard unavailable; ignore cleanly.
    }
  }

  const handleJoinSubmit = () => {
    if (!isJoinCodeValid || isSearching || Boolean(waitingRoom)) return
    onStartMatch({
      mode: 'private',
      topic,
      difficulty,
      privateAction: 'join',
      roomCode: normalizedJoinCode,
    })
  }

  const canLaunchPrimary = matchingPool.length > 0

  const wsLabel =
    wsStatus === 'connected'
      ? 'Live Server Connected'
      : wsStatus === 'connecting'
        ? 'Connecting to Arena…'
        : 'Offline (Ghost Only)'

  return (
    <section className="arena-lobby" aria-label="1v1 Competitive Arena Lobby">
      <div className="arena-lobby-hero">
        <div className="arena-hero-left">
          <div className="arena-eyebrow-row">
            <span className="arena-eyebrow">
              <Swords size={13} strokeWidth={2.2} aria-hidden="true" />
              1v1 Competitive Arena
            </span>
            <span className={`ws-status-pill is-${wsStatus}`}>
              {wsStatus === 'disconnected' ? (
                <WifiOff size={12} strokeWidth={2.1} aria-hidden="true" />
              ) : (
                <Radio size={12} strokeWidth={2.1} aria-hidden="true" />
              )}
              <span>{wsLabel}</span>
            </span>
          </div>
          <h1 className="arena-title">Head-to-Head ML &amp; SQL Duels</h1>
          <p className="arena-subtitle">
            Race a benchmark ghost or join a live WebSocket room across devices so both players load
            the exact same drill with real Pyodide/SQLite scoring.
          </p>
        </div>

        <div className="arena-elo-card">
          <span className="arena-elo-label">Current Rating</span>
          <span className="arena-elo-value mono-num">{userElo} ELO</span>
          <span className="arena-elo-tier">
            {userElo >= 1500 ? 'Principal Tier' : userElo >= 1300 ? 'Staff Tier' : 'Contender Tier'}
          </span>
          <label className="arena-handle-row" htmlFor="arena-player-handle">
            <span className="arena-handle-label">Handle</span>
            <input
              id="arena-player-handle"
              type="text"
              className="arena-handle-input"
              value={playerHandle}
              onChange={(e) => onPlayerHandleChange(e.target.value)}
              maxLength={24}
              placeholder="Your handle"
            />
          </label>
        </div>
      </div>

      <div className="arena-mode-grid" role="radiogroup" aria-label="Select duel mode">
        <button
          type="button"
          className={`arena-mode-card ${mode === 'quick' ? 'is-selected' : ''}`}
          onClick={() => setMode('quick')}
        >
          <div className="arena-mode-icon is-obsidian">
            <Zap size={18} strokeWidth={2} aria-hidden="true" />
          </div>
          <div className="arena-mode-text">
            <strong>Quick Match</strong>
            <p>Simulated rating-matched opponent pacing against a real problem from your filters.</p>
          </div>
        </button>

        <button
          type="button"
          className={`arena-mode-card ${mode === 'ghost' ? 'is-selected' : ''}`}
          onClick={() => setMode('ghost')}
        >
          <div className="arena-mode-icon is-emerald">
            <Shield size={18} strokeWidth={2} aria-hidden="true" />
          </div>
          <div className="arena-mode-text">
            <strong>Ghost Duel vs. Benchmark</strong>
            <p>Solo-paced race against a TensorSpire benchmark timer calibrated by difficulty.</p>
          </div>
        </button>

        <button
          type="button"
          className={`arena-mode-card ${mode === 'private' ? 'is-selected' : ''}`}
          onClick={() => setMode('private')}
        >
          <div className="arena-mode-icon is-obsidian">
            <Users size={18} strokeWidth={2} aria-hidden="true" />
          </div>
          <div className="arena-mode-text">
            <strong>Private Room (Create / Join)</strong>
            <p>Share or enter a deterministic room code so both tabs open the exact same problem.</p>
          </div>
        </button>
      </div>

      <div className="arena-config-card">
        <div className="arena-config-fields">
          <div className="arena-field">
            <label htmlFor="arena-topic-select" className="arena-field-label">
              Topic Focus
            </label>
            <select
              id="arena-topic-select"
              className="filter-select arena-select"
              value={topic}
              onChange={(e) => handleFilterUpdate(e.target.value, difficulty)}
            >
              <option value="all">All Topics (Mixed 144)</option>
              {topics.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </div>

          <div className="arena-field">
            <span className="arena-field-label">
              <Lock size={11} strokeWidth={2.2} aria-hidden="true" /> Difficulty Lock
            </span>
            <div className="segmented-control" role="group" aria-label="Difficulty lock">
              {(['all', 'Easy', 'Medium', 'Hard'] as const).map((level) => (
                <button
                  key={level}
                  type="button"
                  className={`seg-btn ${difficulty === level ? 'is-active' : ''}`}
                  onClick={() => handleFilterUpdate(topic, level)}
                >
                  {level === 'all' ? 'Any' : level}
                </button>
              ))}
            </div>
          </div>
        </div>

        {mode === 'private' && (
          <div className="arena-private-split">
            <div className="arena-private-col">
              <span className="arena-field-label">Shareable Room Code</span>
              <div className="arena-room-row">
                <code className="arena-room-code mono-num">{createdRoomCode}</code>
                <button type="button" className="btn-secondary arena-compact-btn" onClick={handleCopyRoom}>
                  {copiedRoom ? <Check size={12} /> : <Copy size={12} />}
                  <span>{copiedRoom ? 'Copied' : 'Copy'}</span>
                </button>
                <button
                  type="button"
                  className="btn-secondary arena-compact-btn"
                  onClick={() =>
                    setCreatedRoomCode(generateRoomCodeForFilter(problems, topic, difficulty))
                  }
                >
                  <RefreshCw size={12} />
                  <span>New</span>
                </button>
              </div>
              <span className="arena-room-preview mono-num">
                Locked drill: #{createdMatchedProblem.id} &middot; {createdMatchedProblem.topic} &middot;{' '}
                {createdMatchedProblem.difficulty}
              </span>
            </div>

            <div className="arena-private-col">
              <label htmlFor="arena-join-code-input" className="arena-field-label">
                Join Existing Room
              </label>
              <div className="arena-room-row">
                <input
                  id="arena-join-code-input"
                  type="text"
                  className="arena-join-input mono-num"
                  value={joinCodeInput}
                  onChange={(e) => setJoinCodeInput(e.target.value.toUpperCase())}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') handleJoinSubmit()
                  }}
                  placeholder="e.g. TS-GZQH"
                  maxLength={16}
                />
                <button
                  type="button"
                  className="btn-primary arena-compact-btn"
                  disabled={isSearching || Boolean(waitingRoom) || !isJoinCodeValid}
                  onClick={handleJoinSubmit}
                >
                  <LogIn size={12} />
                  <span>Join</span>
                </button>
              </div>
              {joinMatchedProblem ? (
                <span className="arena-room-preview is-matched mono-num">
                  Synced to #{joinMatchedProblem.id} ({joinMatchedProblem.topic} &middot;{' '}
                  {joinMatchedProblem.difficulty} &middot; {joinMatchedProblem.tests.length} checks)
                </span>
              ) : (
                <span className="arena-room-preview">
                  Enter a shared code (2+ chars) to join an existing room or sync the identical drill.
                </span>
              )}
            </div>
          </div>
        )}

        {arenaError && (
          <div className="arena-error-banner" role="alert">
            <AlertCircle size={15} strokeWidth={2} aria-hidden="true" />
            <span>{arenaError}</span>
          </div>
        )}

        {(waitingRoom || isSearching) && (
          <div className="arena-waiting-banner" role="status">
            <div className="arena-waiting-info">
              <Radio size={15} strokeWidth={2.1} className="arena-pulse-icon" aria-hidden="true" />
              {waitingRoom ? (
                <span>
                  Room <strong className="mono-num">{waitingRoom.code}</strong> waiting for opponent
                  on drill <strong className="mono-num">#{waitingRoom.problemId}</strong>…
                </span>
              ) : (
                <span>
                  Searching Quick Match queue for a live contender (auto-fallback to Ghost in 4s)…
                </span>
              )}
            </div>
            <div className="arena-waiting-actions">
              {waitingRoom && (
                <button
                  type="button"
                  className="btn-secondary arena-room-copy"
                  onClick={() => handleCopyWaitingCode(waitingRoom.code)}
                >
                  {copiedWaiting ? <Check size={13} /> : <Copy size={13} />}
                  <span>{copiedWaiting ? 'Copied' : 'Copy Code'}</span>
                </button>
              )}
              <button
                type="button"
                className="btn-secondary arena-room-copy"
                onClick={onStartGhostFallback}
              >
                <Zap size={13} />
                <span>Race Ghost Benchmark</span>
              </button>
              <button
                type="button"
                className="btn-secondary arena-room-copy"
                onClick={onCancelWaiting}
              >
                <X size={13} />
                <span>Cancel</span>
              </button>
            </div>
          </div>
        )}

        {matchingPool.length === 0 && (
          <div className="arena-empty-pool-warn">
            <AlertCircle size={15} strokeWidth={2} aria-hidden="true" />
            <span>
              No drills match <strong>{topic}</strong> + <strong>{difficulty}</strong>. Switch
              Difficulty Lock to <strong>Any</strong> to unlock {topic} drills.
            </span>
          </div>
        )}

        <div className="arena-launch-bar">
          <div className="arena-scoring-preview">
            <span className="mono-num">
              <strong>{matchingPool.length}</strong> matching drill{matchingPool.length === 1 ? '' : 's'}
            </span>
            <span>&middot;</span>
            <span>Rubric:</span>
            <span className="mono-num">Correctness 50 pts</span>
            <span>&middot;</span>
            <span className="mono-num">Speed 25 pts</span>
            <span>&middot;</span>
            <span className="mono-num">Efficiency 25 pts</span>
          </div>

          <button
            type="button"
            className="btn-primary arena-start-btn"
            disabled={isSearching || Boolean(waitingRoom) || !canLaunchPrimary}
            onClick={() =>
              onStartMatch({
                mode,
                topic,
                difficulty,
                privateAction: mode === 'private' ? 'create' : undefined,
                roomCode: mode === 'private' ? createdRoomCode : undefined,
              })
            }
          >
            {waitingRoom
              ? `Waiting in ${waitingRoom.code}…`
              : isSearching
                ? 'Matching opponent…'
                : mode === 'ghost'
                  ? 'Start Ghost Duel →'
                  : mode === 'private'
                    ? `Launch Room ${createdRoomCode} →`
                    : 'Find Quick Match →'}
          </button>
        </div>
      </div>

      <div className="arena-history-card">
        <div className="progress-card-head">
          <h2>
            <History size={15} strokeWidth={2} style={{ marginRight: 7, verticalAlign: '-2px' }} />
            Recent Duels &amp; Match History ({matchHistory.length})
          </h2>
          <span className="section-note">Saved automatically across sessions</span>
        </div>

        {matchHistory.length === 0 ? (
          <div className="arena-empty-history">
            <Swords size={20} strokeWidth={1.8} className="arena-empty-icon" aria-hidden="true" />
            <div>
              <strong>No completed duels yet</strong>
              <p>
                Finish a Ghost Duel, Quick Match, or Private Room run above to log your 100-point
                score breakdown and ELO change here.
              </p>
            </div>
          </div>
        ) : (
          <div className="arena-history-table-wrap">
            <table className="arena-history-table">
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Problem</th>
                  <th>Mode</th>
                  <th>Score /100</th>
                  <th>ELO &Delta;</th>
                </tr>
              </thead>
              <tbody>
                {matchHistory.slice(0, 12).map((item) => (
                  <tr key={item.id}>
                    <td className="mono-num arena-history-date">{formatMatchDate(item.playedAt)}</td>
                    <td>
                      <button
                        type="button"
                        className="history-problem-link"
                        onClick={() => onOpenProblem(item.problemId)}
                      >
                        <span className="mono-num">#{item.problemId}</span> {item.problemTitle}
                      </button>
                    </td>
                    <td className="mono-num">
                      <span className={`history-mode-tag ${item.won ? 'is-win' : 'is-loss'}`}>
                        {item.won ? 'W' : 'L'}
                      </span>{' '}
                      {item.mode === 'private' && item.roomCode
                        ? item.roomCode
                        : item.mode === 'ghost'
                          ? 'Ghost'
                          : 'Quick'}
                    </td>
                    <td className="mono-num">
                      <strong>{item.totalScore}</strong>/100{' '}
                      <span className="arena-history-sub">(vs {item.opponentScore})</span>
                    </td>
                    <td>
                      <span className={`history-elo-delta mono-num ${item.eloDelta >= 0 ? 'is-up' : 'is-down'}`}>
                        {item.eloDelta >= 0 ? `+${item.eloDelta}` : item.eloDelta} ({item.eloAfter})
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  )
}
