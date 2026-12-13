[🇬🇧 English](../en/ARCHITECTURE.md) | 🇧🇷 Português

# ARCHITECTURE — Arc-Forge v2.2

Estúdio independente de difusão **Intel Arc XPU** com **Gateway Web em Rust (`axum`) + Motor MCP Nativo + UI Liquid Glass embutida** e **worker Python XPU headless** (`server.py`).

## Camadas

```
Navegador (HTML / CSS / JS + Canvas HTML5) ─┐
Agentes de IA (HTTP /mcp ou --mcp-stdio)   ─┼─ rust-ui/ (Gateway Axum & Servidor MCP)
                                            │    ├─ UI estática embutida (include_str!: index.html, style.css, app.js)
                                            │    ├─ Motor MCP Nativo em Rust (42 tools, 8 resources, 3 templates, 3 prompts)
                                            │    ├─ Fila FIFO Assíncrona + SSE (/api/v1/jobs/*, jobs_history.jsonl)
                                            │    ├─ Presets (/api/v1/presets, .presets.json) & middleware --api-token
                                            │    ├─ Galeria nativa em Rust (/gallery/*, parser PNG tEXt/iTXt, thumbs 320px)
                                            │    ├─ Downloaders Civitai & HuggingFace Hub (retomada Range, cancel, overwrite guard)
                                            │    ├─ WorkerSupervisor (sobe/monitora/reinicia server.py)
                                            │    └─ Proxy reverso + relay SSE (/api/v1/*, /v1/*)
                                            │         └─ server.py + backend/server/ (Worker FastAPI XPU Headless)
                                            │              ├─ backend/models_registry.py + models/recipes.toml
                                            │              ├─ backend/diffusion_engine/ (sd15, sdxl, sd35, flux, chroma, z_image, moss_image, diffusers_generic)
                                            │              ├─ backend/patcher/ (lora, controlnet, vae [1-pass tiled + escada OOM], unet)
                                            │              ├─ backend/xpu/ (device, config, attention, block_manager, vram_planner, prompt_cache, tiled_diffusion, upscaler)
                                            │              └─ backend/openvino.py (UNet-only NNCF INT8/INT4 opcional + CACHE_DIR)
```

## Subsistemas Principais

- **Runtime Exclusivo Intel Arc XPU:** Execução nativa em PyTorch XPU com seleção automática de `bfloat16`/`fp16`, `channels_last` (NHWC), atenção SDPA fundida `<4 GB`, offload de blocos em CPU pinada e carregamento rápido via `mmap`.
- **Motor MCP Nativo em Rust (`rust-ui/src/mcp.rs`):** Implementa MCP JSON-RPC 2.0 (`2025-03-26`) via Streamable HTTP e stdio sem dependências externas de MCP. Inclui tools visuais em Rust puro (`create_mask`, `compare_images`, `save_reference_image`) e caminhos relativos a `outputs/`.
- **Fila FIFO Assíncrona Unificada (`rust-ui/src/jobs.rs`):** Serializa jobs da Web UI, REST e agentes MCP em uma única fila, persiste histórico em `outputs/.cache/jobs_history.jsonl` e transmite eventos ao vivo via `/api/v1/jobs/events` para sincronizar o Studio.
- **Pipeline Low-VRAM & Imagens Grandes (`backend/xpu/vram_planner.py`, `tiled_diffusion.py`, `prompt_cache.py`):** Stage Isolation sequencial, staging + prefetch no `XPUBlockManager`, Tiled VAE 1-Pass com feathering, Tiled Diffusion latente para 2K–4K+ e `PromptEmbeddingCache` LRU de 256MB.
- **Registry Multi-Modelo (`models/recipes.toml` + `backend/models_registry.py`):** Inspeção apenas de cabeçalho (`.safetensors` / `.gguf`) classifica modelos sem alocar tensores, lê trigger words de LoRAs, detecta encoders/VAEs ausentes e rastreia downloads de dependências (`GET /api/v1/models/downloads`).
- **Configuração Autônoma & Galeria Rust:** `backend/config.py` gerencia opções, caminhos e hashing SHA-256 em cache de forma independente; `rust-ui/src/gallery.rs` faz cache em memória dos metadados PNG e gera thumbnails JPEG 320px em `outputs/.cache/thumbs/`.
