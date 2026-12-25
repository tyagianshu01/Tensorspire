import type { Server } from 'node:http'
import type { HttpServer } from 'vite'

export function attachArenaWebSocket(httpServer: Server | HttpServer): void
