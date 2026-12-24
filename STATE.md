# STATE — Arc-Forge

Atualizado: 2026-12-16 | branch: main (v2.2.0 Pure-XPU + Rust Web Gateway + Native Rust MCP Engine)

## Estado atual

- **Arquitetura 100% Independente (Pure-XPU + Rust Gateway):**
  - Base totalmente desvinculada de camadas legadas; `backend/` usa apenas [backend/config.py](backend/config.py) (`opts`, `models_path`, `sha256_file`) com zero dependências externas de UI Python.
  - Limpeza de legado concluída (2026-12-16): removidos arquivos/pastas obsoletos do antigo WebUI Forge/A1111 e do path OpenVINO removido (`.pylintrc`, `.git-blame-ignore-revs`, `_typos.toml`, `.jules/`, `XPU_JOURNAL.md`, `benchmark_fp8_breakdown.py`, `models/deepbooru/`, `models/karlo/`, `models/svd/`, `models/z123/`, `models/VAE-approx/`, `tests/e2e/`, além de dependências legadas em `requirements_versions.txt`, `.gitignore`, `pyproject.toml`, templates `.github/` e `toml` não usado em `rust-ui/Cargo.toml`).
- **Motor Python XPU Headless (`server.py` + `backend/server/`):**
  - Samplers **Flow Matching** (com shift por resolução p/ FLUX, Chroma, SD3.5, Z-Image, MOSS-Image) e **K-Diffusion** (`Euler a`, `Euler`, `DPM++ 2M`) para SD1.5/SDXL.
  - **Inpainting mascarado** real (`mask_image_b64`), **Live Preview TAESD/linear** via SSE a cada 2 steps, `torch.compile` opt-in no XPU, **Upscaler Neural Tiled** ([backend/xpu/upscaler.py](backend/xpu/upscaler.py)) via `spandrel` (`GET /api/v1/upscalers`, `POST /api/v1/upscale`), `POST /api/v1/models/unload` e `GET /api/v1/models/downloads`.
  - [models/recipes.toml](models/recipes.toml) restaurado e permitido no `.gitignore` para detecção header-only e dependências compartilhadas (`GET /api/v1/recipes`).
- **Gateway Web Rust & Motor MCP Nativo (`rust-ui/`):**
  - **MCP Nativo (`rust-ui/src/mcp.rs`):** Streamable HTTP (`POST /mcp`) e `--mcp-stdio` (standalone ou ponte `--mcp-gateway-url`) com 42 tools, 8 resources, 3 resource templates e 3 prompts (`docs/MCP.md`).
  - **Civitai & HuggingFace Hub (`civitai.rs`, `hf.rs`):** busca compacta com `trained_words` e `sha256`, filtro `base_models`, leitura de `CIVITAI_API_KEY` / `HF_TOKEN`, retomada HTTP `Range`, proteção contra sobrescrita e cancelamento.
  - **Fila Assíncrona & Presets (`jobs.rs`, `presets.rs`):** fila FIFO compartilhada (UI + MCP) com histórico em `outputs/.cache/jobs_history.jsonl`, SSE `/api/v1/jobs/events`, e presets salvos em `outputs/.presets.json` (+ 4 built-ins).
  - **Segurança & Web UI:** `--api-token` / `ARC_FORGE_API_TOKEN` protegendo `/api/*`, `/v1/*`, `/gallery/api/*` e `/mcp`; Web UI sincronizada ao vivo com fila/agente, presets, filtro de base model no Civitai e cancelamento de downloads.
- **Validação em Hardware Real (Arc B580 12GB — 2026-12-16):**
  - **Ambiente verificado:** Python 3.11.16 (`venv/`), `torch 2.17.0.dev20261215+xpu`, Level-Zero V2 `1.18.40674+3`, GPU `Intel(R) Arc(TM) B580 Graphics` (`0xE20B`, 11.6 GiB / 11875 MiB), perfil auto-detectado `B580` (`vram_mode=normal`, `vae_tiled=True`).
  - **Smoke de kernels FP16:** `matmul` 1024×1024 mediana **0.094 ms** (pico alocado 6.00 MiB); `SDPA` `1×8×2048×64` mediana **0.280 ms** (pico alocado 8.06 MiB).
  - **Suítes & Build:** `pytest tests/` **88 passed, 0 failed** (após restaurar `models/recipes.toml` e corrigir `test_fp8_linear_matches_dequantized_reference`); `rust-ui` `cargo test` **17 passed, 0 failed** e binário release `rust-ui/target/release/arc-forge-ui.exe` compilado; worker `server.py` validado na porta 7861 (`GET /api/v1/health`, `/api/v1/memory`, `/api/v1/recipes`, `/api/v1/models`, `/api/v1/loras`, `/api/v1/upscalers` retornando 200 OK).
  - **Pendente de validação E2E com checkpoint:** geração real txt2img/inpaint/upscale (SDXL, Flux, Z-Image, MOSS-Image, 2K–4K tiled) após download do modelo via Civitai API em `models/Stable-diffusion/`.

## Próximos passos (Arc B580)

1. Subir `.\arc-forge.bat` e baixar um checkpoint via API/UI do Civitai para `models/Stable-diffusion/`.
2. Validar geração E2E na B580 (SDXL, Flux, Z-Image, MOSS-Image, Inpaint, Upscale 2×/4×, 2048×2048).
3. Registrar métricas reais de it/s e VRAM pico em `docs/pt-BR/BENCHMARKS.md` e `docs/en/BENCHMARKS.md`.
