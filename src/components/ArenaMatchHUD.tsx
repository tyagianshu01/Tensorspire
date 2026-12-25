import { Award, Clock, Flag, LogOut, RotateCcw, Swords, Trophy } from 'lucide-react'
import type { ArenaMode } from './ArenaLobby'

export type ArenaMatchSummary = {
  passed: number
  total: number
  correctnessScore: number
  speedScore: number
  efficiencyScore: number
  totalScore: number
  opponentScore: number
  eloDelta: number
  userRuntimeMs: number
  opponentRuntimeMs: number
  userMemoryMb: number
  opponentMemoryMb: number
  won: boolean
}

type ArenaMatchHUDProps = {
  mode: ArenaMode
  opponentName: string
  roomCode?: string
  isLiveMultiplayer?: boolean
  opponentDisconnected?: boolean
  userPassed: number
  userTotal: number
  opponentPassed: number
  opponentStatus: 'coding' | 'testing' | 'submitted'
  elapsedSeconds: number
  summary: ArenaMatchSummary | null
  onFinishEarly: () => void
  onLeave: () => void
  onRematch: () => void
}

function formatClock(totalSec: number): string {
  const m = Math.floor(totalSec / 60)
  const s = totalSec % 60
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
}

export function ArenaMatchHUD({
  mode,
  opponentName,
  roomCode,
  isLiveMultiplayer,
  opponentDisconnected,
  userPassed,
  userTotal,
  opponentPassed,
  opponentStatus,
  elapsedSeconds,
  summary,
  onFinishEarly,
  onLeave,
  onRematch,
}: ArenaMatchHUDProps) {
  const safeTotal = Math.max(1, userTotal)
  const userPct = Math.round((userPassed / safeTotal) * 100)
  const oppPct = Math.round((opponentPassed / safeTotal) * 100)

  return (
    <>
      <div className="arena-hud-bar" role="region" aria-label="Live 1v1 match progress">
        <div className="arena-hud-player">
          <div className="arena-hud-meta">
            <span className="arena-hud-name">You</span>
            <span className="arena-hud-badge is-live">Active</span>
            <span className="arena-hud-score mono-num">
              {userPassed}/{userTotal} checks
            </span>
          </div>
          <div className="arena-hud-track">
            <div className="arena-hud-fill is-user" style={{ width: `${userPct}%` }} />
          </div>
        </div>

        <div className="arena-hud-center">
          <span className="arena-hud-mode">
            <Swords size={12} strokeWidth={2.2} aria-hidden="true" />
            {mode === 'ghost' ? 'Ghost Duel' : mode === 'private' ? `Room ${roomCode ?? ''}` : 'Quick Match'}
            <span className={`arena-hud-tier-tag ${isLiveMultiplayer ? 'is-live-ws' : 'is-ghost-tag'}`}>
              {isLiveMultiplayer ? 'Live 1v1' : 'Ghost'}
            </span>
          </span>
          <span className="arena-hud-timer mono-num">
            <Clock size={12} strokeWidth={2} aria-hidden="true" />
            {formatClock(elapsedSeconds)}
          </span>
        </div>

        <div className="arena-hud-player is-right">
          <div className="arena-hud-meta">
            <span className="arena-hud-score mono-num">
              {opponentPassed}/{userTotal} checks
            </span>
            <span
              className={`arena-hud-badge ${opponentDisconnected ? 'is-disconnected' : `is-${opponentStatus}`}`}
            >
              {opponentDisconnected
                ? 'Disconnected'
                : opponentStatus === 'submitted'
                  ? 'Submitted'
                  : opponentStatus === 'testing'
                    ? 'Testing…'
                    : 'Coding'}
            </span>
            <span className="arena-hud-name">{opponentName}</span>
          </div>
          <div className="arena-hud-track">
            <div className="arena-hud-fill is-opp" style={{ width: `${oppPct}%` }} />
          </div>
        </div>

        <div className="arena-hud-actions">
          {!summary && (
            <button
              type="button"
              className="btn-secondary arena-finish-btn"
              title="Submit current score and end duel"
              onClick={onFinishEarly}
            >
              <Flag size={12} strokeWidth={2.1} aria-hidden="true" />
              <span>Finish &amp; Score</span>
            </button>
          )}
          <button type="button" className="btn-ghost arena-leave-btn" onClick={onLeave}>
            <LogOut size={13} strokeWidth={2} aria-hidden="true" />
            <span>Exit</span>
          </button>
        </div>
      </div>

      {summary && (
        <div
          className="arena-result-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Post-match scoring breakdown"
        >
          <div className="arena-result-card">
            <div className="arena-result-header">
              <div className="arena-result-title-group">
                <span className={`arena-outcome-pill ${summary.won ? 'is-win' : 'is-close'}`}>
                  {summary.won ? <Trophy size={14} /> : <Award size={14} />}
                  <span>
                    {summary.won ? 'Victory' : 'Defeat'} &middot; {summary.passed}/{summary.total}{' '}
                    checks
                  </span>
                </span>
                <h2>Scoring Breakdown</h2>
              </div>
              <span className={`arena-elo-delta mono-num ${summary.eloDelta >= 0 ? 'is-up' : 'is-down'}`}>
                {summary.eloDelta >= 0 ? `+${summary.eloDelta}` : summary.eloDelta} ELO
              </span>
            </div>

            <div className="arena-total-score-row">
              <div>
                <div className="arena-big-score mono-num">
                  <strong>{summary.totalScore}</strong>
                  <span>/ 100</span>
                </div>
                <div className="arena-score-sub">
                  Opponent total: <strong className="mono-num">{summary.opponentScore}/100</strong>
                </div>
              </div>

              <div className="arena-rubric-pills">
                <div className="arena-rubric-item">
                  <span>Correctness</span>
                  <strong className="mono-num">{summary.correctnessScore} / 50</strong>
                </div>
                <div className="arena-rubric-item">
                  <span>Speed</span>
                  <strong className="mono-num">{summary.speedScore} / 25</strong>
                </div>
                <div className="arena-rubric-item">
                  <span>Time / Space Efficiency</span>
                  <strong className="mono-num">{summary.efficiencyScore} / 25</strong>
                </div>
              </div>
            </div>

            <div className="arena-perf-compare">
              <div className="arena-perf-block">
                <div className="arena-perf-label">
                  <span>Runtime Execution</span>
                  <span className="mono-num">
                    You: <strong>{summary.userRuntimeMs} ms</strong> vs {opponentName}:{' '}
                    {summary.opponentRuntimeMs} ms
                  </span>
                </div>
                <div className="arena-compare-bars">
                  <div className="arena-bar-row">
                    <span className="arena-bar-tag">You</span>
                    <div className="arena-bar-track">
                      <div
                        className="arena-bar-fill is-user"
                        style={{
                          width: `${Math.min(100, Math.round((summary.userRuntimeMs / Math.max(summary.userRuntimeMs, summary.opponentRuntimeMs, 1)) * 100))}%`,
                        }}
                      />
                    </div>
                  </div>
                  <div className="arena-bar-row">
                    <span className="arena-bar-tag">{opponentName}</span>
                    <div className="arena-bar-track">
                      <div
                        className="arena-bar-fill is-opp"
                        style={{
                          width: `${Math.min(100, Math.round((summary.opponentRuntimeMs / Math.max(summary.userRuntimeMs, summary.opponentRuntimeMs, 1)) * 100))}%`,
                        }}
                      />
                    </div>
                  </div>
                </div>
              </div>

              <div className="arena-perf-block">
                <div className="arena-perf-label">
                  <span>Peak Memory Footprint</span>
                  <span className="mono-num">
                    You: <strong>{summary.userMemoryMb.toFixed(1)} MB</strong> vs {opponentName}:{' '}
                    {summary.opponentMemoryMb.toFixed(1)} MB
                  </span>
                </div>
                <div className="arena-compare-bars">
                  <div className="arena-bar-row">
                    <span className="arena-bar-tag">You</span>
                    <div className="arena-bar-track">
                      <div
                        className="arena-bar-fill is-user"
                        style={{
                          width: `${Math.min(100, Math.round((summary.userMemoryMb / Math.max(summary.userMemoryMb, summary.opponentMemoryMb, 1)) * 100))}%`,
                        }}
                      />
                    </div>
                  </div>
                  <div className="arena-bar-row">
                    <span className="arena-bar-tag">{opponentName}</span>
                    <div className="arena-bar-track">
                      <div
                        className="arena-bar-fill is-opp"
                        style={{
                          width: `${Math.min(100, Math.round((summary.opponentMemoryMb / Math.max(summary.userMemoryMb, summary.opponentMemoryMb, 1)) * 100))}%`,
                        }}
                      />
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <div className="arena-result-actions">
              <button type="button" className="btn-secondary" onClick={onLeave}>
                Return to Lobby
              </button>
              <button type="button" className="btn-primary" onClick={onRematch}>
                <RotateCcw size={13} strokeWidth={2} aria-hidden="true" />
                <span>Play Another Match</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  )
}
