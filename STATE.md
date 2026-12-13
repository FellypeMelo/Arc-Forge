# STATE — Arc-Forge

Atualizado: 2026-12-13 | branch: main (v2.2.0 Pure-XPU + Rust Web Gateway + Native Rust MCP Engine)

## Estado atual

- **Arquitetura 100% Independente (Pure-XPU + Rust Gateway):**
  - Base totalmente desvinculada de camadas legadas; `backend/` usa apenas [backend/config.py](backend/config.py) (`opts`, `models_path`, `sha256_file`) com zero dependências externas de UI Python.
- **Motor Python XPU Headless (`server.py` + `backend/server/`):**
  - Samplers **Flow Matching** (com shift por resolução p/ FLUX, Chroma, SD3.5, Z-Image, MOSS-Image) e **K-Diffusion** (`Euler a`, `Euler`, `DPM++ 2M`) para SD1.5/SDXL.
  - **Inpainting mascarado** real (`mask_image_b64`), **Live Preview TAESD/linear** via SSE a cada 2 steps, `torch.compile` opt-in no XPU, **Upscaler Neural Tiled** ([backend/xpu/upscaler.py](backend/xpu/upscaler.py)) via `spandrel` (`GET /api/v1/upscalers`, `POST /api/v1/upscale`), `POST /api/v1/models/unload` e `GET /api/v1/models/downloads`.
- **Gateway Web Rust & Motor MCP Nativo (`rust-ui/`):**
  - **MCP Nativo (`rust-ui/src/mcp.rs`):** Streamable HTTP (`POST /mcp`) e `--mcp-stdio` (standalone ou ponte `--mcp-gateway-url`) com 42 tools, 8 resources, 3 resource templates e 3 prompts (`docs/MCP.md`).
  - **Civitai & HuggingFace Hub (`civitai.rs`, `hf.rs`):** busca compacta com `trained_words` e `sha256`, filtro `base_models`, leitura de `CIVITAI_API_KEY` / `HF_TOKEN`, retomada HTTP `Range`, proteção contra sobrescrita e cancelamento.
  - **Fila Assíncrona & Presets (`jobs.rs`, `presets.rs`):** fila FIFO compartilhada (UI + MCP) com histórico em `outputs/.cache/jobs_history.jsonl`, SSE `/api/v1/jobs/events`, e presets salvos em `outputs/.presets.json` (+ 4 built-ins).
  - **Segurança & Web UI:** `--api-token` / `ARC_FORGE_API_TOKEN` protegendo `/api/*`, `/v1/*`, `/gallery/api/*` e `/mcp`; Web UI sincronizada ao vivo com fila/agente, presets, filtro de base model no Civitai e cancelamento de downloads.
- **Validação em Hardware Real (honesta):**
  - **Arc B580 (12GB) validado anteriormente:** SDXL (`perfectdeliberate_v50A`) em torch-XPU e OpenVINO INT8/INT4 (`11.98 it/s` INT8 @512, `12.60 it/s` INT4 @512, `3.15 it/s` INT8 @1024), `channels_last` 1.73× em SD1.5.
  - **Pendente de validação E2E em GPU Arc física:** arquitetura v2.2.0 completa (`./arc-forge.sh` / `arc-forge.bat`), Flux, Z-Image, MOSS-Image (Qwen3.5-9B Q4), Inpaint, Upscale Spandrel e 2K–4K tiled.

## Próximos passos (em máquina com Arc B580 / 8GB)

1. Rodar `python -m pytest tests/ -m "not e2e" -q` no `venv` com PyTorch XPU.
2. Subir `./arc-forge.sh` (ou `arc-forge.bat`) e validar geração E2E (SDXL, Flux, Z-Image, MOSS-Image, Inpaint, Upscale 2×/4×, 2048×2048).
3. Atualizar métricas em `docs/pt-BR/BENCHMARKS.md` e `docs/en/BENCHMARKS.md`.
