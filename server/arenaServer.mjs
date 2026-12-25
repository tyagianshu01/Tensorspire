import fs from 'node:fs/promises'
import http from 'node:http'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { attachArenaWebSocket } from './arenaWsHub.mjs'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ROOT_DIR = path.resolve(__dirname, '..')
const DIST_DIR = path.resolve(ROOT_DIR, 'dist')
const PROGRESS_FILE = path.resolve(ROOT_DIR, '.kernellab-progress.json')
const PORT = Number(process.env.PORT) || 3000

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
}

async function handleProgressApi(req, res) {
  if (req.method === 'GET') {
    try {
      const raw = await fs.readFile(PROGRESS_FILE, 'utf8')
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' })
      res.end(raw)
    } catch {
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' })
      res.end(JSON.stringify({ completedIds: [], drafts: {}, notes: {} }))
    }
    return
  }

  if (req.method === 'POST') {
    const chunks = []
    req.on('data', (c) => chunks.push(c))
    req.on('end', async () => {
      try {
        const body = Buffer.concat(chunks).toString('utf8')
        const parsed = JSON.parse(body)
        await fs.writeFile(PROGRESS_FILE, JSON.stringify(parsed, null, 2), 'utf8')
        res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' })
        res.end('{"ok":true}')
      } catch {
        res.writeHead(400, { 'Content-Type': 'application/json; charset=utf-8' })
        res.end('{"ok":false}')
      }
    })
    return
  }

  res.writeHead(405)
  res.end()
}

async function serveStatic(req, res, pathname) {
  const safePath = path.normalize(pathname).replace(/^(\.\.[/\\])+/, '')
  let filePath = path.join(DIST_DIR, safePath === '/' ? 'index.html' : safePath)

  try {
    const stat = await fs.stat(filePath)
    if (stat.isDirectory()) {
      filePath = path.join(filePath, 'index.html')
    }
  } catch {
    filePath = path.join(DIST_DIR, 'index.html')
  }

  try {
    const data = await fs.readFile(filePath)
    const ext = path.extname(filePath).toLowerCase()
    res.writeHead(200, {
      'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
    })
    res.end(data)
  } catch {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' })
    res.end('Build not found. Run `npm run build` before `npm start`.')
  }
}

const server = http.createServer(async (req, res) => {
  const hostHeader = req.headers.host || 'localhost'
  const url = new URL(req.url || '/', `http://${hostHeader}`)
  if (url.pathname === '/api/health') {
    res.writeHead(200, {
      'Content-Type': 'application/json; charset=utf-8',
      'Access-Control-Allow-Origin': '*',
    })
    res.end(JSON.stringify({ ok: true, wsPath: '/ws/arena' }))
    return
  }
  if (url.pathname === '/api/progress') {
    const isLocalHost =
      hostHeader.startsWith('localhost:') ||
      hostHeader === 'localhost' ||
      hostHeader.startsWith('127.0.0.1')
    if (process.env.ENABLE_DISK_PROGRESS === 'true' || isLocalHost) {
      await handleProgressApi(req, res)
    } else {
      res.writeHead(404, { 'Content-Type': 'application/json; charset=utf-8' })
      res.end('{"error":"disk_progress_disabled_in_public_host"}')
    }
    return
  }
  await serveStatic(req, res, url.pathname)
})

attachArenaWebSocket(server)

server.listen(PORT, '0.0.0.0', () => {
  console.log(`TensorSpire production server listening on http://0.0.0.0:${PORT} (WS at /ws/arena)`)
})
