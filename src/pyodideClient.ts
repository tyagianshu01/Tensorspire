import type { RunRequest, RunResponse, WorkerResponseMessage } from './runner.types'

type ActiveJob = {
  id: number
  resolve: (response: RunResponse) => void
  onProgress?: (stage: string) => void
  timeoutId: number
}

const TIMEOUT_MS = 45_000

let sharedWorker: Worker | null = null
let activeJob: ActiveJob | null = null
let nextRequestId = 0

function resetWorker() {
  if (sharedWorker) {
    sharedWorker.terminate()
    sharedWorker = null
  }
}

function getWorker(): Worker {
  if (sharedWorker) {
    return sharedWorker
  }
  const created = new Worker(new URL('./python.worker.ts', import.meta.url), {
    type: 'module',
  })

  created.onmessage = (event: MessageEvent<WorkerResponseMessage>) => {
    const data = event.data
    if (!activeJob || data.id !== activeJob.id) {
      return
    }

    if (data.type === 'progress') {
      activeJob.onProgress?.(data.stage)
      return
    }

    const finished = activeJob
    activeJob = null
    window.clearTimeout(finished.timeoutId)
    finished.resolve(data)
  }

  created.onerror = (event: ErrorEvent) => {
    if (!activeJob) {
      resetWorker()
      return
    }

    const failed = activeJob
    activeJob = null
    window.clearTimeout(failed.timeoutId)
    resetWorker()

    const details = event.message || 'The browser provided no error details.'
    const location = event.filename
      ? `\nError source: ${event.filename}:${event.lineno}:${event.colno}`
      : '\nCheck the browser Network panel for the python.worker script request.'

    failed.resolve({
      id: failed.id,
      type: 'result',
      status: 'error',
      output: '',
      tests: [],
      error: `The local runner worker failed: ${details}${location}`,
    })
  }

  sharedWorker = created
  return created
}

export function runInWorker(
  payload: Omit<RunRequest, 'id'>,
  onProgress?: (stage: string) => void,
): Promise<RunResponse> {
  if (activeJob) {
    cancelActiveWorkerRun()
  }

  const requestId = nextRequestId + 1
  nextRequestId = requestId

  return new Promise<RunResponse>((resolve) => {
    try {
      const worker = getWorker()
      const timeoutId = window.setTimeout(() => {
        if (!activeJob || activeJob.id !== requestId) {
          return
        }
        activeJob = null
        resetWorker()
        resolve({
          id: requestId,
          type: 'result',
          status: 'error',
          output: '',
          tests: [],
          error: 'Execution exceeded 45 seconds and was stopped.',
        })
      }, TIMEOUT_MS)

      activeJob = {
        id: requestId,
        resolve,
        onProgress,
        timeoutId,
      }

      worker.postMessage({
        ...payload,
        id: requestId,
      } satisfies RunRequest)
    } catch (error) {
      resolve({
        id: requestId,
        type: 'result',
        status: 'error',
        output: '',
        tests: [],
        error: error instanceof Error ? error.message : String(error),
      })
    }
  })
}

export function cancelActiveWorkerRun() {
  if (!activeJob) {
    return
  }
  const cancelled = activeJob
  activeJob = null
  window.clearTimeout(cancelled.timeoutId)
  resetWorker()
  cancelled.resolve({
    id: cancelled.id,
    type: 'result',
    status: 'error',
    output: '',
    tests: [],
    error: 'Execution stopped by user.',
  })
}
