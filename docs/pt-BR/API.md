[🇬🇧 English](../en/API.md) | 🇧🇷 Português

# API — Arc-Forge (v2.2)

Interface atual: **Gateway Web Rust (`arc-forge-ui`, porta 7860) + Motor Python XPU Headless (`server.py`, porta 7861) + Motor MCP Nativo (`/mcp` e `--mcp-stdio`)**. Zero Gradio.

## Como sobe

- `./arc-forge.sh` / `arc-forge.bat` → compila/executa `arc-forge-ui` na porta `7860`, que supervisiona o worker Python (`server.py`) na porta `7861`.
- `--no-spawn` → inicia o Gateway Rust sem subir worker Python local.
- `--api-token <TOKEN>` (ou `ARC_FORGE_API_TOKEN`) → exige `Authorization: Bearer <TOKEN>`, `X-API-Key: <TOKEN>` ou `?token=<TOKEN>` em `/api/*`, `/v1/*`, `/gallery/api/*` e `/mcp`.

## Endpoints do Gateway Rust (`:7860`)

### Fila Assíncrona de Jobs & Sync ao Vivo
- `POST /api/v1/jobs` — enfileira `{ kind: "generate" | "upscale", source?: "ui" | "mcp" | "api", payload }` (retorna `202 Accepted`).
- `GET /api/v1/jobs` — lista jobs ativos e histórico recente (`outputs/.cache/jobs_history.jsonl`).
- `GET /api/v1/jobs/{id}` · `POST /api/v1/jobs/{id}/cancel` · `DELETE /api/v1/jobs/completed`.
- `GET /api/v1/jobs/events` — SSE ao vivo (`snapshot`, `job_queued`, `job_started`, `job_done`, `job_cancelled`, `job_error`).

### Presets
- `GET /api/v1/presets` · `POST /api/v1/presets` · `DELETE /api/v1/presets/{name}` (persistência em `outputs/.presets.json` + 4 presets built-in).

### Galeria
- `GET /gallery/api/images?q=&page=&limit=` · `DELETE /gallery/api/images/{*path}`
- `GET /gallery/thumbs/{*path}` · `GET /gallery/files/{*path}`

### Civitai & HuggingFace Hub
- `GET /api/v1/civitai/models` (`source`, `query`, `types`, `base_models`, `tag`, `sort`, `page`, `limit`, `nsfw`) · `GET /api/v1/civitai/models/{id}`
- `POST /api/v1/civitai/download` · `GET /api/v1/civitai/downloads` · `POST /api/v1/civitai/downloads/{id}/cancel`
- `GET /api/v1/hf/models` · `GET /api/v1/hf/files` · `POST /api/v1/hf/download` · `GET /api/v1/hf/downloads` · `POST /api/v1/hf/downloads/{id}/cancel`

### Worker & MCP
- `GET /api/v1/worker/status` · `POST /api/v1/worker/restart`
- `POST /mcp` (Streamable HTTP JSON-RPC 2.0; ver [MCP.md](../MCP.md)).

## Endpoints do Worker Python XPU (`:7861`, com proxy em `:7860`)

- `GET /api/v1/health` · `GET /api/v1/memory` · `POST /api/v1/plan`
- `GET /api/v1/models` · `GET /api/v1/recipes` · `GET /api/v1/loras` · `GET /api/v1/upscalers`
- `POST /api/v1/models/load` · `POST /api/v1/models/unload` · `POST /api/v1/models/download` · `GET /api/v1/models/downloads`
- `POST /api/v1/generate` · `POST /api/v1/upscale` · `POST /api/v1/interrupt`
- `POST /v1/images/generations` (compatível com OpenAI Images API)
- `GET /api/v1/events` (SSE de progresso/preview TAESD) · `WS /api/v1/ws`
