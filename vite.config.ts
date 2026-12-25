import fs from 'node:fs/promises'
import path from 'node:path'
import react from '@vitejs/plugin-react'
import { defineConfig, type Plugin } from 'vite'
import { attachArenaWebSocket } from './server/arenaWsHub.mjs'

const PROGRESS_FILE = path.resolve(process.cwd(), '.kernellab-progress.json')

function localServerPlugin(): Plugin {
  return {
    name: 'tensorspire-local-server',
    configureServer(server) {
      if (server.httpServer) {
        attachArenaWebSocket(server.httpServer)
      }

      server.middlewares.use('/api/progress', async (req, res, next) => {
        if (req.method === 'GET') {
          try {
            const raw = await fs.readFile(PROGRESS_FILE, 'utf8')
            res.statusCode = 200
            res.setHeader('Content-Type', 'application/json')
            res.end(raw)
          } catch {
            res.statusCode = 200
            res.setHeader('Content-Type', 'application/json')
            res.end(JSON.stringify({ completedIds: [], drafts: {}, notes: {} }))
          }
          return
        }

        if (req.method === 'POST') {
          const chunks: Buffer[] = []
          req.on('data', (chunk: Buffer) => chunks.push(chunk))
          req.on('end', async () => {
            try {
              const body = Buffer.concat(chunks).toString('utf8')
              const parsed = JSON.parse(body) as Record<string, unknown>
              await fs.writeFile(
                PROGRESS_FILE,
                JSON.stringify(parsed, null, 2),
                'utf8',
              )
              res.statusCode = 200
              res.setHeader('Content-Type', 'application/json')
              res.end('{"ok":true}')
            } catch {
              res.statusCode = 400
              res.setHeader('Content-Type', 'application/json')
              res.end('{"ok":false}')
            }
          })
          return
        }

        next()
      })
    },
  }
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), localServerPlugin()],
})
