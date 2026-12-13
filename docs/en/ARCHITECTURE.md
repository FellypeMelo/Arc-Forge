🇬🇧 English | [🇧🇷 Português](../pt-BR/ARCHITECTURE.md)

# ARCHITECTURE — Arc-Forge v2.2

Standalone **Intel Arc XPU** diffusion studio with a **Rust (`axum`) Web Gateway + Native MCP Engine + Embedded Liquid Glass UI** and a **headless Python XPU worker** (`server.py`).

## Layers

```
Browser (HTML / CSS / JS + HTML5 Canvas)  ──┐
AI Agents (HTTP /mcp or --mcp-stdio)       ─┼─ rust-ui/ (Axum Gateway & MCP Server)
                                            │    ├─ Embedded static UI (include_str!: index.html, style.css, app.js)
                                            │    ├─ Native Rust MCP Engine (42 tools, 8 resources, 3 templates, 3 prompts)
                                            │    ├─ Async FIFO Job Queue + SSE (/api/v1/jobs/*, jobs_history.jsonl)
                                            │    ├─ Presets (/api/v1/presets, .presets.json) & --api-token auth middleware
                                            │    ├─ Native Rust Gallery (/gallery/*, PNG tEXt/iTXt parser, 320px thumbs)
                                            │    ├─ Civitai & HuggingFace Hub downloaders (Range resume, cancel, overwrite guard)
                                            │    ├─ WorkerSupervisor (spawns/monitors/restarts server.py)
                                            │    └─ Reverse proxy + SSE relay (/api/v1/*, /v1/*)
                                            │         └─ server.py + backend/server/ (Headless FastAPI XPU Worker)
                                            │              ├─ backend/models_registry.py + models/recipes.toml
                                            │              ├─ backend/diffusion_engine/ (sd15, sdxl, sd35, flux, chroma, z_image, moss_image, diffusers_generic)
                                            │              ├─ backend/patcher/ (lora, controlnet, vae [1-pass tiled + OOM ladder], unet)
                                            │              ├─ backend/xpu/ (device, config, attention, block_manager, vram_planner, prompt_cache, tiled_diffusion, upscaler)
                                            │              └─ backend/openvino.py (opt-in UNet-only NNCF INT8/INT4 + CACHE_DIR)
```

## Key Subsystems

- **XPU-Only Runtime:** Native Intel Arc PyTorch XPU execution with automatic `bfloat16`/`fp16` precision, `channels_last` (NHWC), `<4 GB` chunked fused SDPA attention, CPU-pinned block offloading, and `mmap` checkpoint loading.
- **Native Rust MCP Engine (`rust-ui/src/mcp.rs`):** Implements MCP JSON-RPC 2.0 (`2025-03-26`) over Streamable HTTP and stdio with zero external MCP runtime dependencies. Includes pure-Rust vision tools (`create_mask`, `compare_images`, `save_reference_image`) and outputs-relative path handling.
- **Unified Async FIFO Queue (`rust-ui/src/jobs.rs`):** Serializes UI, REST, and MCP generation/upscale jobs through one queue, persists history in `outputs/.cache/jobs_history.jsonl`, and streams live updates via `/api/v1/jobs/events` to synchronize the Studio UI.
- **Low-VRAM & Big-Image Pipeline (`backend/xpu/vram_planner.py`, `tiled_diffusion.py`, `prompt_cache.py`):** Sequential Stage Isolation, `XPUBlockManager` staging + prefetch, Single-Pass Feathered Tiled VAE, Latent Tiled Diffusion for 2K–4K+, and 256MB LRU `PromptEmbeddingCache`.
- **Multi-Model Registry (`models/recipes.toml` + `backend/models_registry.py`):** Header-only `.safetensors` / `.gguf` inspection classifies models without loading weights into RAM, extracts LoRA trigger words, detects missing shared encoders/VAEs, and tracks Python dependency downloads (`GET /api/v1/models/downloads`).
- **Self-Contained Config & Rust Gallery:** `backend/config.py` manages backend options, paths, and cached SHA-256 hashing cleanly; `rust-ui/src/gallery.rs` caches parsed PNG metadata in memory and generates 320px JPEG thumbnails under `outputs/.cache/thumbs/`.
