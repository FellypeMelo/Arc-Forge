🇬🇧 English | [🇧🇷 Português](../pt-BR/DECISIONS.md)

# DECISIONS — Arc-Forge (ADRs)

Architectural Decision Records documenting the engineering choices behind Arc-Forge (`context → decision → consequence`).

## ADR-001 — Standalone Intel Arc XPU Studio Architecture

Context: General-purpose diffusion UIs carried heavy multi-vendor backends and legacy monolith coupling that slowed startup and blocked headless/agent automation. Decision: Establish Arc-Forge as an independent, XPU-only diffusion studio organized around `backend/xpu/`, `backend/diffusion_engine/`, `backend/server/`, and `rust-ui/`. Consequence: Clean ownership, fast startup, and direct control over memory, UI, and MCP transports.

## ADR-002 — Native PyTorch XPU, No IPEX

Context: IPEX (`intel-extension-for-pytorch`) historically lagged behind PyTorch releases and added fragile packaging constraints. Decision: Use native PyTorch XPU wheels (`install-pytorch-xpu.bat` on Windows, `--index-url https://download.pytorch.org/whl/xpu` on Linux). Consequence: Fewer dependencies and a clean upgrade path.

## ADR-003 — Chunked SDPA Attention (4GB Driver Allocation Guard)

Context: Intel Arc drivers fail when a single contiguous buffer allocation exceeds 4GB (`compute-runtime#627`). Decision: `attention_xpu_chunked` runs SDPA in chunks per batch and per query-sequence for GQA, enabled by default. Consequence: High-resolution latent attention succeeds reliably with minimal overhead.

## ADR-004 — `channels_last` (NHWC) Default ON

Context: Conv2D throughput on Intel Arc B580 showed a major gap under NCHW vs NHWC. Decision: Measured 1.73× speedup (SD 1.5 512×512/20: 6.84s → 3.95s); keep `channels_last` enabled by default on XPU Conv2D pipelines. Consequence: Substantial speedups on convolutional UNets.

## ADR-005 — FP16/BF16 Default, FP8 Opt-In

Context: Arc hardware executes FP16/BF16 reliably; FP8 support varies by kernel/model. Decision: Default to FP16/BF16 precision and keep FP8 opt-in with automatic fallback when unsupported. Consequence: Stability first.

## ADR-006 — Tiled VAE: Forced Tiled Encode, Single-Shot Decode with OOM Fallback

Context: High-resolution VAE encoding spikes VRAM above 12GB, while decode ≤1024px fits (~4.6GB) and runs 2–3× faster un-tiled. Decision: Enable `VAE_ENCODE_ALWAYS_TILED` per GPU profile and run single-shot decode with automatic OOM→tiled fallback in `backend/patcher/vae.py`. Consequence: Speed at standard resolutions without OOM at high resolutions.

## ADR-007 — Dynamic Block Offload Only When Needed

Context: Always-on CPU offload wastes bandwidth when models already fit in VRAM. Decision: Activate persistent pinned-memory parameter/buffer staging (`XPUBlockManager`) only when the VRAM planner predicts the model exceeds the target budget. Consequence: Large DiT models run on 8GB cards without penalizing 12–16GB fits.

## ADR-008 — Persistent SYCL / oneDNN Kernel Cache

Context: Re-JITing SYCL kernels on every launch made cold runs slow. Decision: Set `SYCL_CACHE_PERSISTENT=1`, `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMAND_LISTS=1`, and `ONEDNN_PRIMITIVE_CACHE_CAPACITY=1024` before importing `torch` in `server.py`. Consequence: Warm launches start quickly.

## ADR-009 — OpenVINO UNet-Only + NNCF INT8/INT4 + `CACHE_DIR` (Opt-In)

Context: Wrapping text encoders and VAEs in OpenVINO broke tensor contracts, and kernel recompilation on every load was slow. Decision: Keep CLIP and VAE on torch/XPU and run only the UNet through OpenVINO with `CACHE_DIR` compiled blob caching and optional NNCF INT8/INT4 compression. Consequence: Measured B580 SDXL@512 throughput of 11.98 it/s (INT8) and 12.60 it/s (INT4).

## ADR-010 — Vendored Token Merging (`backend/misc/tomesd.py`)

Context: Token merging accelerates UNet attention at ratios of 0.3–0.5 without requiring an external `tomesd` wheel. Decision: Keep the self-contained implementation in `backend/misc/tomesd.py`. Consequence: Zero external runtime dependency.

## ADR-011 — Remove Legacy Monolith UI, CUDA & Non-XPU Paths

Context: Maintaining CUDA, xformers, DirectML, MPS, ROCm, IPEX, and legacy UI code (~170k LOC) created dead code, slow startup, and GIL contention. Decision: Remove all non-XPU backends and legacy UI modules entirely; isolate options and paths in `backend/config.py`. Consequence: Predictable XPU+CPU codebase.

## ADR-012 — Rust Web Gateway + Embedded Liquid Glass UI + Headless Python XPU Worker

Context: Python-hosted UIs suffered from slow boot, GIL stalls during gallery scanning, and limited canvas ergonomics for inpainting and MOSS-Image layout boxes. Decision: Run Python headless (`server.py` + `backend/server/`) behind a single Rust `axum` binary (`rust-ui/`) serving embedded HTML/CSS/JS, a native PNG-metadata gallery with 320px thumbnails, and `WorkerSupervisor`. Consequence: Instant UI startup, non-blocking gallery I/O, and automatic worker recovery.

## ADR-013 — Strict Stage Isolation, VRAM Planner & Declarative Recipes

Context: Large DiTs and heavy text encoders (FLUX T5-XXL, Z-Image Qwen3, MOSS-Image Qwen3.5-9B) cannot coexist in 8–12GB VRAM, especially at 2K–4K. Decision: Enforce sequential stage eviction (`StageIsolator`), buffer-aware block offload (`XPUBlockManager`), 1-pass tiled VAE, latent tiled diffusion, `PromptEmbeddingCache`, and `models/recipes.toml` header-only detection. Consequence: Predictable low-VRAM execution and 1-click shared dependency downloads.

## ADR-014 — Native Rust MCP Engine, Unified FIFO Queue & Optional `--api-token`

Context: AI agents need reliable, low-token control over generation, masking, comparison, model discovery (Civitai + HuggingFace Hub), and presets without duplicating VRAM or racing with the Web UI. Decision: Embed a zero-extra-crate MCP JSON-RPC 2.0 server (`rust-ui/src/mcp.rs`) supporting Streamable HTTP (`/mcp`) and `--mcp-stdio`, route all UI/REST/MCP generation through a single FIFO `JobManager` (`jobs.rs`) with live SSE sync, and add constant-time `--api-token` middleware (`main.rs`). Consequence: Full AI-agent control synchronized live with the browser Studio.
