import { debuggingLabProblems } from './data/debuggingLab'
import { mlOptimizationProblems } from './data/mlOptimization'
import { numpyLinalgProblems } from './data/numpyLinalg'
import { pandasSqlProblems } from './data/pandasSql'
import { statsMetricsProblems } from './data/statsMetrics'
import { theoryByProblemId } from './data/theoryBank'
import type { Problem } from './problems.types'

export type {
  Difficulty,
  ExerciseLanguage,
  ExerciseTest,
  Problem,
  ProblemStatus,
  ProblemTheory,
  TableSchema,
  TheoryDiagramKind,
} from './problems.types'

export { theoryByProblemId }

export type LearningTrack = {
  id: string
  title: string
  subtitle: string
  problemIds: number[]
}

export const problems: Problem[] = [
  ...numpyLinalgProblems,
  ...statsMetricsProblems,
  ...mlOptimizationProblems,
  ...pandasSqlProblems,
  ...debuggingLabProblems,
].sort((a, b) => a.id - b.id)

export const learningTracks: LearningTrack[] = [
  {
    id: 'numpy-linalg',
    title: 'NumPy & Linear Algebra',
    subtitle:
      'Vectorization, numerical stability, PCA, covariance, eigenvalues, Ridge regression, and attention.',
    problemIds: [
      1, 28, 33, 63, 68, 90, 7, 35, 36, 11, 66, 93, 37, 13, 27, 34, 64, 32, 62, 65, 38, 67,
      95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 144,
    ],
  },
  {
    id: 'stats-metrics',
    title: 'Metrics & Statistics',
    subtitle:
      'Uncertainty intervals, divergence, correlation, ranking metrics, calibration, and ROC curves.',
    problemIds: [
      69, 4, 42, 30, 10, 40, 41, 74, 77, 81, 20, 73, 14, 2, 53, 54, 71, 15, 55, 75, 70, 43, 19,
      56, 60, 12, 16, 72, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
      131, 132,
    ],
  },
  {
    id: 'ml-optimization',
    title: 'ML Optimization & Trees',
    subtitle:
      'Leakage-free splitting, gradient updates, AdaGrad, Adam, batch norm, k-means, TF-IDF, and trees.',
    problemIds: [
      9, 76, 80, 5, 57, 91, 18, 29, 48, 45, 46, 31, 47, 49, 17, 79, 39, 44, 58, 59, 61, 78, 82,
      122, 123, 124, 125, 126, 127, 128, 129, 130, 133, 141, 142,
    ],
  },
  {
    id: 'pandas-sql-debugging',
    title: 'Pandas, SQL & Data Bugs',
    subtitle:
      'Grouping, reshaping, imputation, window functions, sessionization, join fan-out, and debugging.',
    problemIds: [
      3, 6, 94, 84, 24, 85, 83, 25, 26, 50, 86, 87, 8, 88, 21, 23, 22, 89, 51, 52, 92,
      134, 135, 136, 137, 138, 139, 140, 143,
    ],
  },
]
