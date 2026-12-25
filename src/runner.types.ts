import type { ExerciseLanguage, ExerciseTest } from './problems.types'

export type RunRequest = {
  id: number
  action: 'run' | 'check'
  language: ExerciseLanguage
  source: string
  tests: ExerciseTest[]
  sampleFixtureSql?: string
  scratchpad?: string
}

export type TestResult = {
  name: string
  passed: boolean
  message?: string
}

export type SqlCellValue = string | number | boolean | null

export type SqlQueryResult = {
  columns: string[]
  rows: SqlCellValue[][]
  truncated: boolean
}

export type RunProgress = {
  id: number
  type: 'progress'
  stage: string
}

export type RunResponse = {
  id: number
  type: 'result'
  status: 'success' | 'error'
  output: string
  outputTruncated?: boolean
  tests: TestResult[]
  sqlResult?: SqlQueryResult
  error?: string
}

export type WorkerResponseMessage = RunProgress | RunResponse
