🇬🇧 English | [🇧🇷 Português](../pt-BR/ROADMAP.md)

# ROADMAP — Arc-Forge

This roadmap is derived from [STATE.md](../../STATE.md), the project's own dated engineering-status log (written in pt-BR, kept at the repository root). STATE.md is the authoritative, continuously-updated source — it is a working session log, not a stable document — so treat anything here as a snapshot restated in English, not a live feed. For the current state, read STATE.md itself.

**Last synced from STATE.md:** 2026-07-09, commit base `57ef2145` (main).

## Current status (as reported in STATE.md on that date)

- Fork of stable-diffusion-webui-forge with an Intel Arc layer (`backend/xpu/`). Works: generates an image on a real Arc B580 (SD1.5 validated, channels_last 1.73x measured). Tests were green on the last run recorded at the time.
- Stack: native PyTorch XPU (not IPEX), Gradio 4.40 UI, FastAPI `/sdapi/v1/*`, diffusers/transformers, optional OpenVINO via optimum-intel.
- At that snapshot: 27 modified files were sitting uncommitted (+838/-562), including deletions of the old `modules/intel/*` / `modules/xpu_specific.py` integration in favor of the current `backend/xpu/` layer. That specific file count is a point-in-time detail from STATE.md, not something re-verified here.

## Gap analysis vs. the Arc Suite's goals

| Goal | Status |
|---|---|
| (a) OpenVINO + compiled cache | PARTIAL — exported IR is cached under `models/OpenVINO/<hash>/`; missing a `CACHE_DIR` for the compiled blob, so kernels recompile on every load |
| (b) SDXL + LoRA + ControlNet | OK on the PyTorch XPU path. Broken on the OpenVINO path (see known issues below) |
| (c) UNet INT8 via NNCF | MISSING — zero NNCF code anywhere in the repo |
| (d) ToMe token merging | OK — tomesd wired (`token_merging_ratio` options, `backend/misc/tomesd.py`) |
| (e) Tiled VAE for 8GB | OK — automatic per GPU (`backend/xpu/config.py`), encode forced tiled, OOM→tiled fallback, Never-OOM extension |
| (f) OpenAI-style `/v1/images` | MISSING — only `/sdapi/v1/txt2img` exists |

## Known issues

1. OpenVINO broken end-to-end: `OpenVINOTextEncoderWrapper` only implements `forward()`, but the engine accesses `text_encoder.transformer.text_model.embeddings` (`classic_engine.py:85`) → `AttributeError` while constructing the engine. Zero tests cover `openvino.py`.
2. OpenVINO SDXL: the wrapper splits `y` incorrectly (passes a 1536-dim embedding where a raw `[B, 6]` time_ids tensor is expected) — `backend/openvino.py:50-57`. It silently ignores `control` (ControlNet becomes a no-op). It also loads the full torch pipeline and then overwrites it (double memory during load).
3. `backend/xpu/deep_cache.py` is orphaned: deliberately disabled because it caches the wrong blocks (see `sampling_function.py:441`). Dead code plus its tests.
4. `vae_cache`: off by default; current call sites are a 100% miss, so it is pure overhead if enabled.
5. Unpinned dependencies: `openvino`, `optimum-intel`, `torch`. `Pillow` is stuck on the old `9.5.0` (known CVEs), plus `protobuf` 3.20 and `httpcore` 0.15.
6. A `MagicMock/` directory at the repo root — a test mock that leaked onto the real filesystem.

## Prioritized backlog

1. Commit the WIP (27 files) — this is a work-loss risk until it lands.
2. OpenVINO: fix the text-encoder wrapper and the SDXL `time_ids`; add `ov_config={"CACHE_DIR": ...}` for a compiled blob; add a smoke test (gaps a, b-OV).
3. NNCF INT8 weight compression for the UNet on the OpenVINO path (gap c).
4. An OpenAI-style `/v1/images/generations` endpoint over the existing queue (gap f).
5. Decide the fate of `deep_cache`: reimplement with deep low-resolution blocks, or delete it along with its tests (see [DECISIONS.md](DECISIONS.md), ADR-008).
6. Fill in a formal benchmark baseline in [BENCHMARKS.md](BENCHMARKS.md) (B580, SD1.5 + SDXL) — the results table is currently empty.
7. Pin `openvino`, `optimum-intel`, and `torch`; evaluate bumping `Pillow` off of `9.5.0`.

## Next 3 tasks (as of the STATE.md snapshot above)

1. Commit the WIP in logical branches.
2. Fix the OpenVINO text encoder + SDXL `time_ids` + `CACHE_DIR`.
3. Fill in the benchmark baseline in `BENCHMARKS.md`.

## Blockers

- Benchmarking and SDXL/Flux validation require real Arc hardware (a B580 is available; an A750 8GB is untested).
- Pending decision: whether to bridge to `stable-diffusion.cpp` (Xe-Diffusion.cpp) for GGUF low-VRAM inference — see [DECISIONS.md](DECISIONS.md), "Pending decisions".
