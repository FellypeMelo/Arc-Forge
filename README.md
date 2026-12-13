<div align="center">

<img src="rust-ui/web/logo.svg" width="76" height="76" alt="Arc-Forge logo" />

# Arc-Forge

**Standalone Intel Arc XPU AI Diffusion Studio & Native Rust MCP Engine**

English | [Português (Brasil)](README.pt-BR.md)

[![Tests](https://github.com/FellypeMelo/Arc-Forge/actions/workflows/tests.yml/badge.svg)](https://github.com/FellypeMelo/Arc-Forge/actions/workflows/tests.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%203.0-blue.svg)](LICENSE.txt)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rust Stable](https://img.shields.io/badge/Rust-stable-000000?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Target: Intel Arc XPU](https://img.shields.io/badge/Target-Intel%20Arc%20XPU-0071C5?logo=intel&logoColor=white)](https://pytorch.org/)
[![MCP Native](https://img.shields.io/badge/MCP-42%20Tools%20%7C%20HTTP%20%26%20Stdio-7C3AED)](docs/MCP.md)

</div>

---

## Overview

**Arc-Forge v2.2** is a purpose-built, standalone AI image generation studio engineered from the ground up for **Intel Arc XPU** graphics and **full AI-agent control**. A single compiled Rust/Axum gateway (`rust-ui/`) serves the embedded Liquid Glass Web UI, manages a unified async FIFO job queue, exposes a native **42-tool Model Context Protocol (MCP)** engine, and supervises a headless PyTorch XPU worker (`server.py` + `backend/`).

## Key Capabilities

- **Pure Intel Arc XPU Engine (Zero CUDA):** 100% native PyTorch XPU execution (`bfloat16`/`fp16`), `channels_last` (NHWC) convolutions, `<4 GB` chunked fused SDPA attention, CPU-pinned block offloading (`backend/xpu/block_manager.py`), strict stage isolation (`StageIsolator`), 1-pass feathered tiled VAE, and `mmap` checkpoint loading.
- **Native Rust MCP Engine (`rust-ui/src/mcp.rs`):** Built directly into the `arc-forge-ui` binary with **Streamable HTTP (`POST /mcp`)** and **`--mcp-stdio`** (standalone or bridged via `--mcp-gateway-url`). Exposes **42 tools**, **8 resources**, **3 resource templates**, and **3 prompts** — allowing AI agents to inspect VRAM, plan execution, search/download models, generate, create inpainting masks, compare variations, upscale, and manage presets.
- **Shared Async FIFO Job Queue + Live Web UI Sync (`rust-ui/src/jobs.rs`):** UI clicks, REST requests, and MCP agents share one serialized GPU queue with JSONL persistence (`outputs/.cache/jobs_history.jsonl`) and real-time SSE (`/api/v1/jobs/events`). When an AI agent generates an image, the Studio updates live.
- **Liquid Glass Studio UI (`rust-ui/web/`):** Single embedded web app with **Studio**, **Styles (LoRAs)**, **Gallery**, **Civitai Browser**, **Presets**, **Erase & Redraw** inpainting canvas, **MOSS Layout Boxes**, **2-Pass Hires.fix**, and **Spandrel Neural Upscaling** (`2×`/`4×`).
- **Built-in Civitai & HuggingFace Hub Integration (`civitai.rs`, `hf.rs`):**
  - **Civitai (`civitai.com` & `civitai.red`):** Compact agent-friendly search returning trigger words (`trained_words`) and `sha256`, `base_models` filtering (`Flux.1 D`, `SDXL 1.0`, `Pony`, `Illustrious`, `SD 1.5`), `CIVITAI_API_KEY` env support, HTTP `Range` resume, overwrite guards (`409 Conflict`), and download cancellation.
  - **HuggingFace Hub:** Repo search, recursive model-file listing, `HF_TOKEN` env support, HTTP `Range` resume, overwrite guards, and cancellation.
- **Autonomous Vision & Editing Tools:** Pure-Rust `create_mask` (feathered/inverted masks saved to `outputs/.masks/`), `compare_images` (2–9 image contact-sheet grids), and `save_reference_image` (`outputs/.refs/`), avoiding multi-MB raw base64 round-trips.
- **Saved Presets & Optional `--api-token` Security:** 4 built-in presets plus persistent user presets (`outputs/.presets.json`), and constant-time Bearer / `X-API-Key` / `?token=` authentication (`--api-token` or `ARC_FORGE_API_TOKEN`) protecting `/api/*`, `/v1/*`, `/gallery/api/*`, and `/mcp`.

---

## Architecture

```mermaid
flowchart LR
    UI["Browser Studio (http://127.0.0.1:7860)"] <-->|"HTTP / SSE"| GW
    Agent["AI Agent (MCP HTTP / --mcp-stdio)"] <-->|"JSON-RPC 2.0"| GW

    subgraph GW["Rust Gateway & MCP Engine (rust-ui/)"]
        Assets["Embedded Liquid Glass UI"]
        MCP["Native MCP Engine (42 Tools, Resources, Prompts)"]
        Jobs["Async FIFO Job Queue + SSE (/api/v1/jobs/*)"]
        Gal["Gallery & PNG Metadata (/gallery/*)"]
        Hubs["Civitai & HuggingFace Hub Downloaders"]
        Presets["Saved Presets & Auth Middleware"]
        Sup["WorkerSupervisor"]
    end

    GW <-->|"HTTP / SSE (127.0.0.1:7861)"| Py["server.py (Headless FastAPI XPU Worker)"]

    subgraph PyBox["Python XPU Engine (backend/)"]
        Py --> Reg["models_registry.py + recipes.toml"]
        Py --> Eng["diffusion_engine/ (SD1.5, SDXL, Flux, Chroma, SD3.5, Z-Image, MOSS)"]
        Py --> XPU["xpu/ (Block Offload, Fused SDPA, VRAM Planner, Tiled Diffusion, Spandrel)"]
    end
```

---

## Quickstart

### Prerequisites

- **GPU:** Intel Arc discrete GPU (A-series or B-series) or Intel Core Ultra integrated Arc graphics.
- **Drivers:** Up-to-date Intel GPU drivers for Linux or Windows.
- **Python:** 3.10+ (`venv` recommended).
- **Rust:** Stable toolchain (`cargo`) to compile `rust-ui` on first launch.

### 1. Clone & Create a Virtual Environment

```bash
git clone https://github.com/FellypeMelo/Arc-Forge.git
cd Arc-Forge
python3 -m venv venv
```

Activate the environment:

- **Linux:** `source venv/bin/activate`
- **Windows (cmd):** `venv\Scripts\activate.bat`

### 2. Install PyTorch XPU & Dependencies

- **Windows:**
  ```bat
  .\install-pytorch-xpu.bat
  pip install -r requirements_versions.txt
  ```
- **Linux:**
  ```bash
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
  pip install -r requirements_versions.txt
  ```

Verify PyTorch sees your Intel Arc GPU:

```bash
python -c "import torch; print(torch.__version__, torch.xpu.is_available())"
```

### 3. Add Models & Launch Arc-Forge

Place checkpoints in `models/Stable-diffusion/`, LoRAs in `models/Lora/`, and upscalers in `models/ESRGAN/` — or launch first and download from the **Civitai** tab or via **MCP** (`civitai_download` / `hf_download`).

- **Linux:** `./arc-forge.sh`
- **Windows:** `.\arc-forge.bat`

Open **`http://127.0.0.1:7860`** in your browser.

### UI-Only Preview Mode (No GPU / No Python Worker)

Explore the Studio, Gallery, Presets, Civitai browser, and `/mcp` control plane without a GPU:

```bash
./arc-forge.sh --no-spawn
```

---

## AI Agent Control via MCP

Connect any MCP client (Antigravity, Claude Desktop, Cursor, etc.) using either transport — see [`docs/MCP.md`](docs/MCP.md) for the complete reference.

### Streamable HTTP (Recommended with Running Studio)

```json
{
  "mcpServers": {
    "arc-forge": {
      "url": "http://127.0.0.1:7860/mcp"
    }
  }
}
```

### Stdio Bridge (Attaches to Running Gateway)

```json
{
  "mcpServers": {
    "arc-forge": {
      "command": "/path/to/Arc-Forge/rust-ui/target/release/arc-forge-ui",
      "args": ["--mcp-stdio", "--mcp-gateway-url", "http://127.0.0.1:7860"]
    }
  }
}
```

### Environment Variables & Security

| Variable | Purpose |
|---|---|
| `CIVITAI_API_KEY` | Automatically used by Civitai search, model detail, and download endpoints/tools when omitted |
| `HF_TOKEN` | Automatically used by HuggingFace Hub search, file listing, and downloads when omitted |
| `ARC_FORGE_API_TOKEN` | Enables Bearer / `X-API-Key` / `?token=` protection on `/api/*`, `/v1/*`, `/gallery/api/*`, and `/mcp` (also `--api-token`) |

---

## Supported Models & Directory Layout

Model recipes and auto-step detection live in [`models/recipes.toml`](models/recipes.toml) and [`backend/models_registry.py`](backend/models_registry.py):

| Architecture | Location | Notes |
|---|---|---|
| **SD 1.5** | `models/Stable-diffusion/` | Standard checkpoints & single-file weights |
| **SDXL / Turbo / Lightning** | `models/Stable-diffusion/` | Automatic distilled step detection (4–8 steps vs 25) |
| **FLUX.1-dev / FLUX.1-schnell** | `models/Stable-diffusion/` + `models/shared/` | Standard & Schnell recipes, GGUF support |
| **Chroma** | `models/Stable-diffusion/` + `models/shared/` | DiT architecture with shared text encoders |
| **SD 3 / SD 3.5** | `models/Stable-diffusion/` + `models/shared/` | Medium / Large checkpoints |
| **Z-Image / Z-Image Turbo** | `models/Stable-diffusion/` + `models/shared/` | Distilled and base recipes |
| **MOSS-Image** | `models/Stable-diffusion/` + `models/shared/` | 5B DiT + Qwen3.5-9B + FLUX.2 VAE + regional layout boxes |
| **Generic Diffusers** | `models/Stable-diffusion/` | HuggingFace Diffusers pipeline directories |

```text
models/
├── Stable-diffusion/   # Checkpoints, single-file DiTs, GGUF, Diffusers folders
├── Lora/               # LoRA, LoCon, DoRA weights
├── ESRGAN/             # Neural upscalers (ESRGAN, SwinIR, etc.)
├── VAE/                # Standalone VAE weights
├── unet/               # Standalone UNet / DiT weights (HF downloads)
├── clip/               # Standalone text encoders (HF downloads)
├── shared/             # Shared encoders & VAEs (T5-XXL, CLIP-L, Qwen3-4B, Qwen3.5-9B, FLUX VAE)
└── recipes.toml        # Model architecture profiles & default sampler/step recipes
```

---

## Intel Arc Hardware Support

| GPU | VRAM | Intended Execution Profile |
|---|---|---|
| **Arc B580** | 12 GB | High-speed resident mode; pinned-CPU block offload for large DiT models |
| **Arc B570** | 10 GB | Balanced resident / block-offload mode |
| **Arc A770** | 16 GB / 8 GB | 16 GB resident for most pipelines; 8 GB uses dynamic block offload |
| **Arc A750 / A580** | 8 GB | Dynamic CPU-pinned block offload + chunked SDPA `<4 GB` safety guard |
| **Arc A380** | 6 GB | Aggressive block offload + tiled VAE/diffusion for tight VRAM |
| **Core Ultra (iGPU)** | Shared | Shared system memory fallback (`XPU` unified memory profile) |

> [!NOTE]
> **Validation Honesty:** Only **Intel Arc B580 (12 GB)** has recorded physical GPU benchmark runs (SD 1.5 NHWC / SDXL). End-to-end validation of the v2.2 Rust Gateway + MCP Engine + Python XPU worker across Flux, SD 3.5, Z-Image, MOSS-Image, and other Arc SKUs on physical hardware is pending.

---

## API Overview & Testing

### Key Gateway & Worker Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /mcp` | Native MCP JSON-RPC 2.0 Streamable HTTP endpoint (42 tools, resources, prompts) |
| `POST /api/v1/jobs`, `GET /api/v1/jobs`, `GET /api/v1/jobs/events` | Unified async FIFO job queue and live SSE event stream |
| `GET /api/v1/presets`, `POST /api/v1/presets`, `DELETE /api/v1/presets/{name}` | Built-in and persisted generation presets |
| `POST /api/v1/generate`, `POST /api/v1/upscale`, `POST /api/v1/interrupt` | Direct generation, Spandrel/Lanczos upscale, and safe interruption |
| `POST /api/v1/models/load`, `POST /api/v1/models/unload`, `GET /api/v1/models/downloads` | Model lifecycle and Python dependency download tracking |
| `POST /v1/images/generations` | OpenAI Images API-compatible endpoint |
| `GET /api/v1/civitai/*`, `POST /api/v1/civitai/*` | Allowlisted Civitai search, model detail, resumable download, and cancel |
| `GET /api/v1/hf/*`, `POST /api/v1/hf/*` | HuggingFace Hub search, file listing, resumable download, and cancel |
| `GET /gallery/api/images`, `/gallery/thumbs/{path}`, `/gallery/files/{path}` | Cached PNG metadata gallery and thumbnails |

### Local Testing & CI

Automated CI ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs Python tests, Rust tests, JS syntax checks, and `pip-audit` on every push and pull request:

```bash
python -m pytest tests/ -m "not e2e" -q
cd rust-ui && cargo test && cargo build --release
node --check rust-ui/web/app.js
```

---

## Documentation, Contributing & Security

- [MCP Engine Reference](docs/MCP.md)
- [Documentation Index](docs/README.md)
- [Project Status](STATE.md)
- [Code Quality Standards](QUALITY.md)
- [Contributing Guide](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)
- [Changelog](CHANGELOG.md)

## License & Technology Stack

Arc-Forge is licensed under the **GNU Affero General Public License v3.0** — see [`LICENSE.txt`](LICENSE.txt).

Powered by **Intel PyTorch XPU**, **Rust (Axum / Tokio)**, **Model Context Protocol (MCP)**, **HuggingFace Diffusers**, and **Spandrel**.
