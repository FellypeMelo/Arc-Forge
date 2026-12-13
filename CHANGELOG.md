# Changelog

All notable changes to **Arc-Forge** are documented in this file.

## v2.2.0 (2026-12-13)

- **Native Rust MCP Engine (`rust-ui/src/mcp.rs`):** Full AI agent control via Streamable HTTP (`POST /mcp`) and `--mcp-stdio` (standalone or attached via `--mcp-gateway-url`), exposing **42 tools**, **8 resources**, **3 resource templates**, and **3 prompts**.
- **Async FIFO Job Queue (`rust-ui/src/jobs.rs`):** Unified queue for UI, HTTP API, and MCP jobs with `outputs/.cache/jobs_history.jsonl` persistence, `/api/v1/jobs/*` endpoints, and live SSE `/api/v1/jobs/events`.
- **Civitai Upgrades & HuggingFace Hub (`civitai.rs`, `hf.rs`):** Compact Civitai search returning `trained_words` and `sha256`, `base_models`/`tag` filters, `CIVITAI_API_KEY` & `HF_TOKEN` env support, HTTP `Range` resume, overwrite guards (`409`), and download cancellation.
- **Autonomous Agent Vision & Presets (`mcp.rs`, `presets.rs`):** `create_mask` (feathered/inverted masks in `outputs/.masks/`), `compare_images` contact-sheet grids, `save_reference_image`, and saved presets (`outputs/.presets.json` + 4 built-ins).
- **Security & Web UI Live Sync:** Optional `--api-token` / `ARC_FORGE_API_TOKEN` protecting `/api/*`, `/v1/*`, `/gallery/api/*`, and `/mcp`; live Web UI queue/agent indicator and automatic stage/gallery sync; `POST /api/v1/models/unload` and `GET /api/v1/models/downloads` on the Python XPU worker.

## v2.1.0 (2026-12-08)

- **Standalone Pure-XPU + Rust Web Gateway:** Removed all legacy UI/monolith layers (~170k LOC) in favor of the headless FastAPI worker (`server.py` + `backend/server/`) and the Rust/Axum Liquid Glass Studio (`rust-ui/`).
- **Expanded Diffusion Engine & Features:** Flow Matching resolution shifting (FLUX, Chroma, SD 3.5, Z-Image, MOSS-Image), K-Diffusion (`Euler a`, `Euler`, `DPM++ 2M`), masked latent inpainting, live TAESD/linear SSE previews, `torch.compile` opt-in, and tiled Spandrel upscaling (`backend/xpu/upscaler.py`).

## v2.0.0 (2026-07-09)

- **Intel Arc Native PyTorch XPU Layer (`backend/xpu/`):** Native PyTorch XPU execution (`bfloat16`/`fp16`, `channels_last` NHWC, `<4 GB` chunked fused SDPA, CPU-pinned block offloading, tiled VAE, and OpenVINO opt-in UNet INT8/INT4 with `CACHE_DIR`).
