🇬🇧 English | [🇧🇷 Português](../pt-BR/API.md)

# API — Arc-Forge (v2.2)

Current architecture: **Rust Web Gateway (`arc-forge-ui`, port 7860) + Headless Python XPU Worker (`server.py`, port 7861) + Native Rust MCP Engine (`/mcp` and `--mcp-stdio`)**. Zero Gradio.

## Startup

- `./arc-forge.sh` / `arc-forge.bat` → builds/runs `arc-forge-ui` on port `7860`, supervising `server.py` on port `7861`.
- `--no-spawn` → starts the Rust Gateway without spawning a local Python worker.
- `--api-token <TOKEN>` (or `ARC_FORGE_API_TOKEN`) → requires `Authorization: Bearer <TOKEN>`, `X-API-Key: <TOKEN>`, or `?token=<TOKEN>` on `/api/*`, `/v1/*`, `/gallery/api/*`, and `/mcp`.

## Rust Gateway Endpoints (`:7860`)

### Async Job Queue & Live Sync
- `POST /api/v1/jobs` — enqueue `{ kind: "generate" | "upscale", source?: "ui" | "mcp" | "api", payload }` (`202 Accepted`).
- `GET /api/v1/jobs` — list active jobs and recent history (`outputs/.cache/jobs_history.jsonl`).
- `GET /api/v1/jobs/{id}` · `POST /api/v1/jobs/{id}/cancel` · `DELETE /api/v1/jobs/completed`.
- `GET /api/v1/jobs/events` — live SSE (`snapshot`, `job_queued`, `job_started`, `job_done`, `job_cancelled`, `job_error`).

### Presets
- `GET /api/v1/presets` · `POST /api/v1/presets` · `DELETE /api/v1/presets/{name}` (persisted in `outputs/.presets.json` + 4 built-ins).

### Gallery
- `GET /gallery/api/images?q=&page=&limit=` · `DELETE /gallery/api/images/{*path}`
- `GET /gallery/thumbs/{*path}` · `GET /gallery/files/{*path}`

### Civitai & HuggingFace Hub
- `GET /api/v1/civitai/models` (`source`, `query`, `types`, `base_models`, `tag`, `sort`, `page`, `limit`, `nsfw`) · `GET /api/v1/civitai/models/{id}`
- `POST /api/v1/civitai/download` · `GET /api/v1/civitai/downloads` · `POST /api/v1/civitai/downloads/{id}/cancel`
- `GET /api/v1/hf/models` · `GET /api/v1/hf/files` · `POST /api/v1/hf/download` · `GET /api/v1/hf/downloads` · `POST /api/v1/hf/downloads/{id}/cancel`

### Worker & MCP
- `GET /api/v1/worker/status` · `POST /api/v1/worker/restart`
- `POST /mcp` (Streamable HTTP JSON-RPC 2.0; see [MCP.md](../MCP.md)).

## Python XPU Worker Endpoints (`:7861`, proxied through `:7860`)

- `GET /api/v1/health` · `GET /api/v1/memory` · `POST /api/v1/plan`
- `GET /api/v1/models` · `GET /api/v1/recipes` · `GET /api/v1/loras` · `GET /api/v1/upscalers`
- `POST /api/v1/models/load` · `POST /api/v1/models/unload` · `POST /api/v1/models/download` · `GET /api/v1/models/downloads`
- `POST /api/v1/generate` · `POST /api/v1/upscale` · `POST /api/v1/interrupt`
- `POST /v1/images/generations` (OpenAI Images API compatible)
- `GET /api/v1/events` (SSE step progress & TAESD preview) · `WS /api/v1/ws`
