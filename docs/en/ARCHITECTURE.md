🇬🇧 English | [🇧🇷 Português](../pt-BR/ARCHITECTURE.md)

# ARCHITECTURE — Arc-Forge

Fork of stable-diffusion-webui-forge (lllyasviel) with its own XPU layer for Intel Arc. Target: native PyTorch XPU (official wheels). **Does not use IPEX** (decision — see [DECISIONS.md](DECISIONS.md), ADR-002).

## Layers

```
webui.py (SYCL/oneDNN env tuning)
  └─ modules/ ........... Gradio 4.40 UI + FastAPI API (/sdapi/v1/*) + processing
       └─ backend/ ...... Forge engine: loader, diffusion_engine, patcher, sampling
            ├─ backend/xpu/ ....... Intel Arc layer (the fork's own)
            └─ backend/openvino.py  alternate inference path (opt-in)
```

## Components

### Forge core (upstream, adapted)
- `backend/loader.py` — `forge_loader()`: detects the checkpoint's architecture (huggingface_guess), assembles HF components, dispatches to the engine via `matched_guesses` (loader.py:618-620). OpenVINO hook at loader.py:547-575.
- `backend/diffusion_engine/` — sd15, sd20, sdxl, sd35, flux, chroma, z_image (Z-Image + Qwen text encoding, a recent addition).
- `backend/patcher/` — lora.py, controlnet.py, vae.py (tiled scale + the "[Arc-Forge Recovery]" OOM fallback ladder, vae.py:154-168), unet.py.
- `backend/memory_management.py` — VRAM states (NORMAL/LOW/NO_VRAM), model load/unload. Arc-specific points: auto-config on import (L146-172), XPU block offload (L885-893), channels_last (L897+).
- `backend/sampling/sampling_function.py` — the denoise loop; clears the VAE cache during prepare (L435-447).
- `modules/api/api.py` — A1111-style API, `/sdapi/v1/txt2img`, `/sdapi/v1/img2img`, etc. **There is no** OpenAI-compatible endpoint.
- `extensions-builtin/` — sd_forge_lora, sd_forge_controlnet, sd_forge_multidiffusion (tiled diffusion), sd_forge_neveroom (forces NO_VRAM + VAE_ALWAYS_TILED).
- `backend/misc/tomesd.py` — **vendored** ToMe (TomePatcher). Applied by `modules/sd_models.py:apply_token_merging()` (L456), called from processing.py (txt2img/hires/img2img). The `tomesd` pip package listed in requirements is not actually used.

### Arc layer (`backend/xpu/`)
| File | Role |
|---|---|
| `device.py` | Arc GPU detection (model, VRAM) |
| `config.py` | Per-GPU table (B580…A310): vram_mode, vae_tiled, inference_memory; optimal dtype (FP16/FP8 experimental); global flags (native attention, channels_last) |
| `attention.py` | Chunked SDPA — works around the Arc driver's 4GB single-allocation limit (chunk per batch; per sequence when GQA/Flux) |
| `block_manager.py` | JIT block-level offload (pinned staging buffers) — only activates when the model does not fit in VRAM (memory_management.py:885) |
| `architecture.py` | Single source of truth for UNet/MMDiT block recognition (used by block_manager and deep_cache) |
| `vae_cache.py` | Exact-match (MD5) cache of decoded VAE tiles — **wired but off by default** (current call sites never hit the cache) |
| `deep_cache.py` | DeepCache — **deliberately disabled** (the implementation caches outer blocks, not deep ones; see sampling_function.py:441-447) |
| `memory.py` | free memory / stats / empty_cache for XPU |
| `safety.py`, `stats.py` | guards and telemetry |

### OpenVINO layer (`backend/openvino.py`, opt-in via `openvino_enable`)
- Converts a checkpoint → diffusers pipeline → OpenVINO IR, cached under `models/OpenVINO/<sha256>/`.
- Replaces unet/vae/text_encoder with torch.nn.Module wrappers that delegate to the OV runtime (loader.py:573-575).
- Structural limitations (state as of 2026-07): **likely crashes end-to-end** — `OpenVINOTextEncoderWrapper` only implements `forward()`, but `ClassicTextProcessingEngine` accesses `text_encoder.transformer.text_model.embeddings` (classic_engine.py:85) → `AttributeError` while building the engine. LoRA/ControlNet **do not flow through** the wrappers (Forge's patches operate on torch weights, and `control` is ignored). The SDXL wrapper splits `y` into text_embeds(1280)+time_ids — but `y` in Forge is a pooled+Fourier time-embedding (1536-dim), not the raw `[B, 6]` time_ids that the diffusers/OV UNet expects. The cache holds the exported IR, **not** a compiled blob (no OV runtime `CACHE_DIR`). The torch path is loaded in full and then overwritten (double memory during load). Zero tests cover openvino.py.

### Arc UI
- `scripts/arc_settings.py` — an "Intel Arc" section in Settings: precision mode (FP16/FP8), headroom, native attention, VAE cache, channels_last. Pushes values into `backend/xpu/config.py` via callbacks (breaks the backend↔modules circular dependency).

## Data flow (txt2img)

```
UI/API → modules/processing.py
  → apply_token_merging (ToMe, if ratio>0)
  → sampling_prepare: load_models_gpu (memory_management decides residency;
      XPU: block offload if it doesn't fit; channels_last on convs)
  → sampling loop: UNet fwd
      → attention: if XPU+native → attention_xpu_chunked (respects the 4GB limit)
      → (OpenVINO on: fwd delegates to the OV runtime)
  → VAE decode (backend/patcher/vae.py)
      → single-shot; OOM → fallback ladder: cache clear → tiled → tiled 32x32
      → encode on Arc <16GB: always tiled (VAE_ENCODE_ALWAYS_TILED)
  → image → modules/images.py (save + metadata)
```

## Boot

`webui.py` sets SYCL/oneDNN env vars (persistent kernel cache `SYCL_CACHE_PERSISTENT=1`, immediate command lists) BEFORE importing torch → `initialize_forge()` → `initialize.initialize()` → Gradio + FastAPI. Arc auto-config runs when `memory_management` is imported (detects the GPU, applies vae_tiled/vram_mode).

## Tests

`tests/` — mock-based unit tests (run without a GPU): test_xpu_config, test_xpu_attention, test_xpu_block_manager, test_xpu_deep_cache, test_xpu_architecture, plus inherited utils tests. No integration or real-generation tests.
