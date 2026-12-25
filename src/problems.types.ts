export type Difficulty = 'Easy' | 'Medium' | 'Hard'
export type ExerciseLanguage = 'python' | 'sql'
export type ProblemStatus = 'preview' | 'study' | 'reference-ready'

export type TheoryDiagramKind =
  | 'scaling-range'
  | 'vector-angle'
  | 'sigmoid-softmax'
  | 'leakage-split'
  | 'gd-landscape'
  | 'pca-eigen'
  | 'attention-matrix'
  | 'tree-split'
  | 'kmeans-voronoi'
  | 'confusion-roc'
  | 'calibration-bins'
  | 'sql-fanout-window'

export type ProblemTheory = {
  whereUsed: string
  whyItMatters: string
  mathIntuition: string[]
  keyFormulas: string[]
  diagram: TheoryDiagramKind
  diagramCaption: string
}

export type ExerciseTest = {
  name: string
  code: string
}

export type TableSchema = {
  name: string
  columns: { name: string; type: string }[]
  sampleRows?: (string | number | null)[][]
}

export type Problem = {
  id: number
  title: string
  topic: string
  difficulty: Difficulty
  time: string
  language: ExerciseLanguage
  status: ProblemStatus
  tags: string[]
  prerequisites: number[]
  learningGoal: string
  prompt: string
  constraints: string[]
  signature: string
  example: string
  schemas?: TableSchema[]
  sampleFixtureSql?: string
  runSnippet?: string
  starterCode: string
  referenceSolution: string
  explanation: string
  complexity: string
  commonMistakes: string[]
  tests: ExerciseTest[]
  hints: string[]
}
