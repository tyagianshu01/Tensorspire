import { WebSocketServer } from 'ws'

const ATTACHED_SYMBOL = Symbol.for('tensorspire.arenaWsAttached')

function safeSend(ws, payload) {
  if (!ws || ws.readyState !== 1) return
  try {
    ws.send(JSON.stringify(payload))
  } catch {
    // Ignore closed socket send errors.
  }
}

function normalizeCode(code) {
  return String(code ?? '')
    .trim()
    .toUpperCase()
    .replace(/[^A-Z0-9-]/g, '')
}

function isCompatibleQuickFilter(a, b) {
  const topicMatch = a.topic === 'all' || b.topic === 'all' || a.topic === b.topic
  const diffMatch = a.difficulty === 'all' || b.difficulty === 'all' || a.difficulty === b.difficulty
  return topicMatch && diffMatch
}

export function attachArenaWebSocket(httpServer) {
  if (!httpServer || httpServer[ATTACHED_SYMBOL]) return
  httpServer[ATTACHED_SYMBOL] = true

  const wss = new WebSocketServer({ noServer: true })

  /** @type {Map<string, { code: string; problemId: number; totalTests: number; status: 'waiting' | 'active'; startedAtMs: number; players: Array<{ ws: any; playerId: string; playerName: string; passed: number; status: string }> }>} */
  const rooms = new Map()

  /** @type {Array<{ ws: any; playerId: string; playerName: string; topic: string; difficulty: string; candidateProblemIds: number[]; totalTestsById: Record<string, number>; timerId: any }>} */
  const quickQueue = []

  function removeFromQueue(ws) {
    for (let i = quickQueue.length - 1; i >= 0; i -= 1) {
      if (quickQueue[i].ws === ws) {
        clearTimeout(quickQueue[i].timerId)
        quickQueue.splice(i, 1)
      }
    }
  }

  function detachFromRooms(ws) {
    for (const [code, room] of rooms.entries()) {
      const idx = room.players.findIndex((p) => p.ws === ws)
      if (idx === -1) continue
      const leaving = room.players[idx]
      room.players.splice(idx, 1)
      if (room.players.length === 0) {
        rooms.delete(code)
      } else {
        for (const peer of room.players) {
          safeSend(peer.ws, {
            type: 'opponent_left',
            roomCode: code,
            playerId: leaving.playerId,
            playerName: leaving.playerName,
          })
        }
        if (room.status === 'waiting') {
          rooms.delete(code)
        }
      }
    }
  }

  function startMatchForRoom(room) {
    room.status = 'active'
    room.startedAtMs = Date.now()
    const [p1, p2] = room.players
    if (p1 && p2) {
      safeSend(p1.ws, {
        type: 'match_started',
        roomCode: room.code,
        problemId: room.problemId,
        totalTests: room.totalTests,
        startedAtMs: room.startedAtMs,
        opponent: { playerId: p2.playerId, playerName: p2.playerName },
      })
      safeSend(p2.ws, {
        type: 'match_started',
        roomCode: room.code,
        problemId: room.problemId,
        totalTests: room.totalTests,
        startedAtMs: room.startedAtMs,
        opponent: { playerId: p1.playerId, playerName: p1.playerName },
      })
    }
  }

  const heartbeatTimer = setInterval(() => {
    for (const client of wss.clients) {
      if (client.isAlive === false) {
        client.terminate()
        continue
      }
      client.isAlive = false
      try {
        client.ping()
      } catch {
        client.terminate()
      }
    }
  }, 30000)

  wss.on('close', () => {
    clearInterval(heartbeatTimer)
  })

  wss.on('connection', (ws) => {
    ws.isAlive = true
    ws.on('pong', () => {
      ws.isAlive = true
    })
    safeSend(ws, { type: 'connected', serverTimeMs: Date.now() })

    ws.on('message', (raw) => {
      let msg
      try {
        msg = JSON.parse(String(raw))
      } catch {
        return
      }
      if (!msg || typeof msg.type !== 'string') return

      if (msg.type === 'ping') {
        safeSend(ws, { type: 'pong', serverTimeMs: Date.now() })
        return
      }

      if (msg.type === 'create_room') {
        removeFromQueue(ws)
        detachFromRooms(ws)

        const code = normalizeCode(msg.roomCode)
        const problemId = Number(msg.problemId)
        const totalTests = Math.max(1, Number(msg.totalTests) || 10)
        if (!code || !Number.isFinite(problemId)) {
          safeSend(ws, { type: 'arena_error', message: 'Invalid room code or problem ID.' })
          return
        }

        const room = {
          code,
          problemId,
          totalTests,
          status: 'waiting',
          startedAtMs: Date.now(),
          players: [
            {
              ws,
              playerId: String(msg.playerId || 'host'),
              playerName: String(msg.playerName || 'Host'),
              passed: 0,
              status: 'coding',
            },
          ],
        }
        rooms.set(code, room)
        safeSend(ws, {
          type: 'room_waiting',
          roomCode: code,
          problemId,
          totalTests,
        })
        return
      }

      if (msg.type === 'join_room') {
        removeFromQueue(ws)
        detachFromRooms(ws)

        const code = normalizeCode(msg.roomCode)
        if (!code) {
          safeSend(ws, { type: 'arena_error', message: 'Enter a valid room code.' })
          return
        }

        const playerObj = {
          ws,
          playerId: String(msg.playerId || 'guest'),
          playerName: String(msg.playerName || 'Challenger'),
          passed: 0,
          status: 'coding',
        }

        const existing = rooms.get(code)
        if (!existing) {
          // If host hasn't clicked Create yet (or reconnect), create a deterministic waiting room cleanly
          const fallbackProblemId = Number(msg.problemId)
          const fallbackTotal = Math.max(1, Number(msg.totalTests) || 10)
          if (!Number.isFinite(fallbackProblemId)) {
            safeSend(ws, { type: 'arena_error', message: `Room ${code} does not exist yet.` })
            return
          }
          const created = {
            code,
            problemId: fallbackProblemId,
            totalTests: fallbackTotal,
            status: 'waiting',
            startedAtMs: Date.now(),
            players: [playerObj],
          }
          rooms.set(code, created)
          safeSend(ws, {
            type: 'room_waiting',
            roomCode: code,
            problemId: fallbackProblemId,
            totalTests: fallbackTotal,
          })
          return
        }

        if (existing.players.length >= 2) {
          safeSend(ws, { type: 'arena_error', message: `Room ${code} already has 2 players.` })
          return
        }

        existing.players.push(playerObj)
        startMatchForRoom(existing)
        return
      }

      if (msg.type === 'quick_match') {
        removeFromQueue(ws)
        detachFromRooms(ws)

        const topic = String(msg.topic || 'all')
        const difficulty = String(msg.difficulty || 'all')
        const candidateProblemIds = Array.isArray(msg.candidateProblemIds)
          ? msg.candidateProblemIds.map(Number).filter(Number.isFinite)
          : []
        const totalTestsById =
          msg.totalTestsById && typeof msg.totalTestsById === 'object' ? msg.totalTestsById : {}
        const entry = {
          ws,
          playerId: String(msg.playerId || 'anon'),
          playerName: String(msg.playerName || 'Challenger'),
          topic,
          difficulty,
          candidateProblemIds,
          totalTestsById,
          timerId: null,
        }

        const partnerIdx = quickQueue.findIndex(
          (other) =>
            other.ws !== ws &&
            other.playerId !== entry.playerId &&
            isCompatibleQuickFilter(other, entry),
        )

        if (partnerIdx >= 0) {
          const [partner] = quickQueue.splice(partnerIdx, 1)
          clearTimeout(partner.timerId)

          const sharedIds = partner.candidateProblemIds.filter((id) =>
            entry.candidateProblemIds.includes(id),
          )
          const pool =
            sharedIds.length > 0
              ? sharedIds
              : entry.candidateProblemIds.length > 0
                ? entry.candidateProblemIds
                : [1]
          const pickedId = pool[Math.floor(Math.random() * pool.length)]
          const totalTests = Math.max(
            1,
            Number(entry.totalTestsById[String(pickedId)] || partner.totalTestsById[String(pickedId)] || 10),
          )
          const code = `QM-${Math.random().toString(36).slice(2, 6).toUpperCase()}`
          const room = {
            code,
            problemId: pickedId,
            totalTests,
            status: 'active',
            startedAtMs: Date.now(),
            players: [
              {
                ws: partner.ws,
                playerId: partner.playerId,
                playerName: partner.playerName,
                passed: 0,
                status: 'coding',
              },
              {
                ws: entry.ws,
                playerId: entry.playerId,
                playerName: entry.playerName,
                passed: 0,
                status: 'coding',
              },
            ],
          }
          rooms.set(code, room)
          startMatchForRoom(room)
          return
        }

        entry.timerId = setTimeout(() => {
          const idx = quickQueue.indexOf(entry)
          if (idx !== -1) {
            quickQueue.splice(idx, 1)
            safeSend(ws, { type: 'quick_match_fallback' })
          }
        }, 4000)

        quickQueue.push(entry)
        safeSend(ws, { type: 'quick_match_queued' })
        return
      }

      if (msg.type === 'progress') {
        const code = normalizeCode(msg.roomCode)
        const room = rooms.get(code)
        if (!room) return
        const sender = room.players.find((p) => p.ws === ws)
        if (!sender) return

        sender.passed = Math.max(sender.passed, Number(msg.passed) || 0)
        sender.status = String(msg.status || 'coding')

        for (const peer of room.players) {
          if (peer.ws === ws) continue
          safeSend(peer.ws, {
            type: 'opponent_update',
            roomCode: code,
            passed: sender.passed,
            total: room.totalTests,
            status: sender.status,
            durationMs: typeof msg.durationMs === 'number' ? msg.durationMs : undefined,
            submittedScore:
              typeof msg.totalScore === 'number'
                ? {
                    totalScore: msg.totalScore,
                    correctnessScore: msg.correctnessScore,
                    speedScore: msg.speedScore,
                    efficiencyScore: msg.efficiencyScore,
                    runtimeMs: msg.runtimeMs,
                    passed: sender.passed,
                  }
                : undefined,
          })
        }
        return
      }

      if (msg.type === 'leave_room') {
        removeFromQueue(ws)
        detachFromRooms(ws)
      }
    })

    ws.on('close', () => {
      removeFromQueue(ws)
      detachFromRooms(ws)
    })
  })

  httpServer.on('upgrade', (req, socket, head) => {
    try {
      const host = req.headers.host || 'localhost'
      const parsed = new URL(req.url || '/', `http://${host}`)
      if (parsed.pathname !== '/ws/arena') {
        // Leave Vite HMR (/ or custom path) untouched.
        return
      }
      wss.handleUpgrade(req, socket, head, (ws) => {
        wss.emit('connection', ws, req)
      })
    } catch {
      // Ignore malformed upgrade URLs cleanly.
    }
  })
}
