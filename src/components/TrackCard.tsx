import { ArrowRight, CheckCircle2 } from 'lucide-react'
import type { LearningTrack } from '../problems'
import { TrackIllustration } from './TopicThumbnail'

type TrackCardProps = {
  track: LearningTrack
  solvedCount: number
  totalCount: number
  nextProblemId?: number
  isSelected?: boolean
  compact?: boolean
  onToggleFilter: () => void
  onResumeProblem: (id: number) => void
}

export function TrackCard({
  track,
  solvedCount,
  totalCount,
  nextProblemId,
  isSelected = false,
  compact = false,
  onToggleFilter,
  onResumeProblem,
}: TrackCardProps) {
  const pct = totalCount > 0 ? Math.round((solvedCount / totalCount) * 100) : 0
  const isComplete = totalCount > 0 && solvedCount === totalCount
  const radius = 20
  const circumference = 2 * Math.PI * radius
  const dashOffset = circumference * (1 - pct / 100)

  return (
    <article className={`track-card ${isSelected ? 'is-selected' : ''} ${compact ? 'is-compact' : ''}`}>
      <div className="track-card-top">
        <TrackIllustration trackId={track.id} className="track-card-illus" />

        <div className="track-ring-wrap" title={`${pct}% complete (${solvedCount}/${totalCount})`}>
          <svg width="50" height="50" viewBox="0 0 50 50" aria-hidden="true">
            <circle
              cx="25"
              cy="25"
              r={radius}
              fill="none"
              stroke="#E2E8F0"
              strokeWidth="4"
            />
            <circle
              cx="25"
              cy="25"
              r={radius}
              fill="none"
              stroke={isComplete ? '#059669' : '#0F172A'}
              strokeWidth="4"
              strokeLinecap="round"
              strokeDasharray={circumference}
              strokeDashoffset={dashOffset}
              transform="rotate(-90 25 25)"
            />
          </svg>
          <span className="track-ring-pct mono-num">{pct}%</span>
        </div>
      </div>

      <div className="track-card-body">
        <h3 className="track-card-title">{track.title}</h3>
        <p className="track-card-subtitle">{track.subtitle}</p>
      </div>

      <div className="track-card-footer">
        <div className="track-card-stat">
          {isComplete && <CheckCircle2 size={14} className="track-done-icon" aria-hidden="true" />}
          <span className="mono-num">
            <strong>{solvedCount}</strong> / {totalCount} solved
          </span>
        </div>

        <div className="track-card-actions">
          <button
            type="button"
            className={`track-filter-btn ${isSelected ? 'is-active' : ''}`}
            onClick={onToggleFilter}
          >
            {isSelected ? 'Filtered' : 'Filter'}
          </button>

          {nextProblemId !== undefined && (
            <button
              type="button"
              className="track-resume-btn"
              onClick={() => onResumeProblem(nextProblemId)}
            >
              <span>{isComplete ? `Review #${nextProblemId}` : `Resume #${nextProblemId}`}</span>
              <ArrowRight size={13} strokeWidth={2} aria-hidden="true" />
            </button>
          )}
        </div>
      </div>
    </article>
  )
}
