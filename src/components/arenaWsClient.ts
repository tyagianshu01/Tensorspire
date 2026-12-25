export type WsConnectionStatus = 'connecting' | 'connected' | 'disconnected'

export type ArenaServerMessage =
  | { type: 'connected'; serverTimeMs: number }
  | { type: 'pong'; serverTimeMs: number }
  | { type: 'room_waiting'; roomCode: string; problemId: number; totalTests: number }
  | {
      type: 'match_started'
      roomCode: string
      problemId: number
      totalTests: number
      startedAtMs: number
      opponent: { playerId: string; playerName: string }
    }
  | { type: 'quick_match_queued' }
  | { type: 'quick_match_fallback' }
  | {
      type: 'opponent_update'
      roomCode: string
      passed: number
      total: number
      status: 'coding' | 'testing' | 'submitted'
      durationMs?: number
      submittedScore?: {
        totalScore: number
        correctnessScore: number
        speedScore: number
        efficiencyScore: number
        runtimeMs: number
        passed: number
      }
    }
  | { type: 'opponent_left'; roomCode: string; playerId: string; playerName: string }
  | { type: 'arena_error'; message: string }

const PLAYER_ID_KEY = 'mlprob.playerId.v1'
const PLAYER_HANDLE_KEY = 'mlprob.playerHandle.v1'

export function getOrCreatePlayerId(): string {
  try {
    const existing = window.localStorage.getItem(PLAYER_ID_KEY)
    if (existing) return existing
    const created = `u_${Math.random().toString(36).slice(2, 10)}`
    window.localStorage.setItem(PLAYER_ID_KEY, created)
    return created
  } catch {
    return `u_${Math.random().toString(36).slice(2, 10)}`
  }
}

export function readPlayerHandle(): string {
  try {
    const existing = window.localStorage.getItem(PLAYER_HANDLE_KEY)
    if (existing && existing.trim()) return existing
    const created = `Player-${Math.floor(1000 + Math.random() * 9000)}`
    window.localStorage.setItem(PLAYER_HANDLE_KEY, created)
    return created
  } catch {
    return 'Player-1024'
  }
}

export function writePlayerHandle(handle: string) {
  try {
    window.localStorage.setItem(PLAYER_HANDLE_KEY, handle)
  } catch {
    // Ignore storage errors.
  }
}

export function resolveArenaWsUrl(): string {
  const custom = import.meta.env.VITE_ARENA_WS_URL as string | undefined
  if (custom && custom.trim().length > 0) {
    let url = custom.trim()
    if (url.startsWith('https://')) url = `wss://${url.slice(8)}`
    else if (url.startsWith('http://')) url = `ws://${url.slice(7)}`
    if (url.endsWith('/')) url = url.slice(0, -1)
    if (!url.endsWith('/ws/arena')) url = `${url}/ws/arena`
    return url
  }
  const host = window.location.hostname
  if (
    host === 'tensorspire.pages.dev' ||
    host.endsWith('.tensorspire.pages.dev') ||
    host === 'theprojectbox.xyz' ||
    host === 'www.theprojectbox.xyz'
  ) {
    return 'wss://tensorspire-ws.onrender.com/ws/arena'
  }
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}/ws/arena`
}

export class ArenaSocketClient {
  private ws: WebSocket | null = null
  private reconnectTimer: number | undefined
  private pingTimer: number | undefined
  private closedByCaller = false
  private status: WsConnectionStatus = 'disconnected'
  private readonly onMessage: (msg: ArenaServerMessage) => void
  private readonly onStatus: (status: WsConnectionStatus) => void
  private pendingQueue: string[] = []

  constructor(
    onMessage: (msg: ArenaServerMessage) => void,
    onStatus: (status: WsConnectionStatus) => void,
  ) {
    this.onMessage = onMessage
    this.onStatus = onStatus
  }

  private setStatus(next: WsConnectionStatus) {
    this.status = next
    this.onStatus(next)
  }

  getStatus(): WsConnectionStatus {
    return this.status
  }

  connect() {
    this.closedByCaller = false
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return
    }
    this.setStatus('connecting')
    try {
      const socket = new WebSocket(resolveArenaWsUrl())
      this.ws = socket

      socket.addEventListener('open', () => {
        this.setStatus('connected')
        this.startPingLoop()
        while (this.pendingQueue.length > 0 && socket.readyState === WebSocket.OPEN) {
          const item = this.pendingQueue.shift()
          if (item) socket.send(item)
        }
      })

      socket.addEventListener('message', (event) => {
        try {
          const parsed = JSON.parse(String(event.data)) as ArenaServerMessage
          if (parsed && typeof parsed.type === 'string') {
            this.onMessage(parsed)
          }
        } catch {
          // Ignore malformed payloads cleanly.
        }
      })

      socket.addEventListener('close', () => {
        this.stopPingLoop()
        this.ws = null
        this.setStatus('disconnected')
        if (!this.closedByCaller) {
          this.reconnectTimer = window.setTimeout(() => this.connect(), 2500)
        }
      })

      socket.addEventListener('error', () => {
        // Close handler manages reconnect cleanly.
      })
    } catch {
      this.setStatus('disconnected')
    }
  }

  send(payload: Record<string, unknown>): boolean {
    const encoded = JSON.stringify(payload)
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(encoded)
      return true
    }
    this.pendingQueue.push(encoded)
    this.connect()
    return false
  }

  private startPingLoop() {
    this.stopPingLoop()
    this.pingTimer = window.setInterval(() => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ type: 'ping' }))
      }
    }, 30000)
  }

  private stopPingLoop() {
    if (this.pingTimer !== undefined) {
      window.clearInterval(this.pingTimer)
      this.pingTimer = undefined
    }
  }

  disconnect() {
    this.closedByCaller = true
    this.stopPingLoop()
    if (this.reconnectTimer !== undefined) {
      window.clearTimeout(this.reconnectTimer)
      this.reconnectTimer = undefined
    }
    this.pendingQueue = []
    if (this.ws) {
      this.ws.close()
      this.ws = null
    }
    this.setStatus('disconnected')
  }
}
