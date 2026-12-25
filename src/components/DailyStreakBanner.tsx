import { Calendar, CheckCircle2, Flame, Play } from 'lucide-react'
import type { Problem } from '../problems'
import type { HeatmapCell } from '../progressStore'

type DailyStreakBannerProps = {
  dailyProblem: Problem
  isDailySolved: boolean
  streakDays: number
  activeDaysCount: number
  solvedTotal: number
  totalProblems: number
  heatmapCells: HeatmapCell[]
  onSolveDaily: (id: number) => void
}

export function DailyStreakBanner({
  dailyProblem,
  isDailySolved,
  streakDays,
  activeDaysCount,
  solvedTotal,
  totalProblems,
  heatmapCells,
  onSolveDaily,
}: DailyStreakBannerProps) {
  return (
    <section className="daily-streak-banner" aria-label="Daily challenge and streak">
      <div className="daily-drill-card">
        <div className="daily-drill-eyebrow">
          <span className="daily-badge">
            <Calendar size={12} strokeWidth={2} aria-hidden="true" />
            Daily Drill
          </span>
          <span className="daily-topic-pill">{dailyProblem.topic}</span>
          <span className={`daily-diff-pill diff-${dailyProblem.difficulty.toLowerCase()}`}>
            {dailyProblem.difficulty}
          </span>
          <span className="daily-meta mono-num">
            #{dailyProblem.id} &middot; {dailyProblem.time}
          </span>
        </div>

        <div className="daily-drill-content">
          <div>
            <h2 className="daily-drill-title">{dailyProblem.title}</h2>
            <p className="daily-drill-goal">{dailyProblem.learningGoal}</p>
          </div>

          <button
            type="button"
            className={`btn-primary daily-cta-btn ${isDailySolved ? 'is-completed' : ''}`}
            onClick={() => onSolveDaily(dailyProblem.id)}
          >
            {isDailySolved ? (
              <>
                <CheckCircle2 size={14} strokeWidth={2.2} aria-hidden="true" />
                <span>Solved &middot; Review</span>
              </>
            ) : (
              <>
                <Play size={13} strokeWidth={2.4} aria-hidden="true" />
                <span>Solve Now</span>
              </>
            )}
          </button>
        </div>
      </div>

      <div className="streak-heatmap-card">
        <div className="streak-header">
          <div className="streak-stat">
            <span className={`streak-flame-badge ${streakDays > 0 ? 'is-lit' : ''}`}>
              <Flame size={15} strokeWidth={2.2} aria-hidden="true" />
            </span>
            <div>
              <div className="streak-value mono-num">
                {streakDays} day{streakDays === 1 ? '' : 's'}
              </div>
              <div className="streak-label">Current streak</div>
            </div>
          </div>

          <div className="streak-divider" aria-hidden="true" />

          <div className="streak-summary-right">
            <span className="mono-num streak-solved-count">
              <strong>{solvedTotal}</strong>/{totalProblems} solved
            </span>
            <span className="streak-active-days mono-num">
              {activeDaysCount} active day{activeDaysCount === 1 ? '' : 's'} (90d)
            </span>
          </div>
        </div>

        <div
          className="heatmap-grid-90"
          role="img"
          aria-label={`90-day practice heatmap showing ${activeDaysCount} active days`}
        >
          {heatmapCells.map((cell) => (
            <span
              key={cell.date}
              className={`heatmap-cell level-${cell.level}`}
              title={`${cell.date}: ${cell.count} solved`}
            />
          ))}
        </div>
      </div>
    </section>
  )
}
