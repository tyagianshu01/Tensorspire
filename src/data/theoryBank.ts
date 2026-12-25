import type { ProblemTheory } from '../problems.types'
import { theoryPart1 } from './theoryPart1'
import { theoryPart2 } from './theoryPart2'
import { theoryPart3 } from './theoryPart3'

export const theoryByProblemId: Record<number, ProblemTheory> = {
  ...theoryPart1,
  ...theoryPart2,
  ...theoryPart3,
}
