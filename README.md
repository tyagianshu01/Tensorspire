# TensorSpire

A practical coding workbench for Python, NumPy, Pandas, SQLite, and machine learning drills.

## Run locally

```sh
npm install
npm run dev
```

Open the URL printed by Vite (normally `http://localhost:5173`). Keep the Vite server running while using the app; don't open `index.html` directly or use a static-file server, because the code runner uses a Vite-built Web Worker.

The problem workspace includes local Python and SQL checks. Python runs through Pyodide in a browser Web Worker and downloads the runtime and packages from jsDelivr on first use, so allow network access to `cdn.jsdelivr.net`. These visible browser-side checks are for practice, not a secure judge.

## Checks & Production Hosting

```sh
npm run lint
npm run build
npm start
```

- `npm run dev` attaches the local 1v1 Arena WebSocket hub at `/ws/arena` directly inside Vite dev mode.
- `npm run build` followed by `npm start` runs `server/arenaServer.mjs` on `PORT` (default `3000`), serving the production `dist/` bundle, `/api/health`, `/api/progress` (localhost only), and live 1v1 WebSocket multiplayer at `/ws/arena`.
- For split static frontend + separate Node WebSocket backend hosting, set `VITE_ARENA_WS_URL` (for example `wss://tensorspire-ws.onrender.com/ws/arena`) at build time.
- `npm run verify:bank` verifies all 144 problems and their local test suites.

See [agent.md](./agent.md) for the codebase map and runner troubleshooting, and [plan.md](./plan.md) for the product direction and implementation roadmap.
