🇬🇧 English | [🇧🇷 Português](../pt-BR/DECISIONS.md)

# DECISIONS — Arc-Forge (ADRs)

Retroactive ADRs: decisions already visible in the code. Short format: context → decision → consequence.

## ADR-001 — Fork of Forge, not a new app

Context: needed a complete SD stack (UI, LoRA, ControlNet, extensions) on Arc. Decision: fork stable-diffusion-webui-forge; isolate the Arc layer in `backend/xpu/`. Consequence: inherits the whole ecosystem; the cost is a harder rebase against upstream.

## ADR-002 — Native PyTorch XPU, no IPEX

Context: IPEX (intel-extension-for-pytorch) has historically been fragile and lagged behind torch releases. Decision: native torch XPU wheels (stable or nightly via `install-pytorch-xpu.bat`); IPEX env vars deliberately omitted (`webui.py:6-8`). Consequence: fewer dependencies, a clean upgrade path; loses IPEX-specific kernels.

## ADR-003 — Own chunked attention (4GB limit)

Context: the Arc driver does not allocate a single block >4GB (compute-runtime#627). Decision: `attention_xpu_chunked` — SDPA in chunks per batch; per query-sequence chunking for GQA. Default ON, toggle for debugging only. Consequence: high resolutions work; slight overhead when chunking triggers.

## ADR-004 — channels_last (NHWC) default ON

Context: uncertainty about a regression on B580. Decision: measured on real hardware — 1.73x faster (SD1.5 512x512/20: 6.84s→3.95s), confirmed correct. Default ON; toggle for SDXL/Flux, which are not validated. Consequence: a large gain on convs; residual risk on untested architectures.

## ADR-005 — FP16 default, FP8 opt-in

Context: Arc performs well on FP16/BF16; FP8 is experimental. Decision: `arc_precision_mode` defaults to "Auto (FP16)", "FP8 (Turbo)" is opt-in on B580+ with a fallback if torch lacks float8. Consequence: stability first; FP8 has a loose microbenchmark (`benchmark_fp8_breakdown.py`) but no quality validation.

## ADR-006 — Tiled VAE: encode forced, decode with fallback

Context: high-res encode blows past 12GB; decode ≤1024px fits (~4.6GB) and single-shot is 2-3x faster than tiled. Decision: `VAE_ENCODE_ALWAYS_TILED` per GPU config; single-shot decode with an OOM→tiled fallback in `backend/patcher/vae.py`. Consequence: speed without OOM.

## ADR-007 — Block offload only when it doesn't fit

Context: an older version enabled offload in NORMAL_VRAM — overhead for zero benefit. Decision: only activate when `model_gpu_memory_when_using_cpu_swap != -1` (`memory_management.py:885`). Persistent pinned-memory staging per parameter. Consequence: large models run on 8GB; no cost when the model already fits.

## ADR-008 — DeepCache deliberately disabled

Context: the current implementation caches OUTER high-res blocks — saves almost nothing, degrades quality, desyncs 2nd-order samplers. Decision: do not enable it (`sampling_function.py:441`); code kept for a future reimplementation with deep blocks. Consequence: dead code in the repo until a decision is made (see Pending).

## ADR-009 — OpenVINO as an optional path, off by default

Context: OV can accelerate on Intel, but integrating it with the Forge pipeline (LoRA/CN/patches) is invasive. Decision: `openvino_enable` flag (default off); wrappers replace unet/vae/text_encoder in the loader; IR cached by sha256 under `models/OpenVINO/`. Consequence: an isolated experimental path; LoRA/ControlNet do not work on it; missing a compiled-blob cache (CACHE_DIR). State as of 2026-07: broken end-to-end (text encoder wrapper without `.transformer` → `AttributeError` in the engine; wrong SDXL time_ids) — see [STATE.md](../../STATE.md), issues 1-2. Architecture accepted; the fix is pending.

## ADR-011 — Vendored ToMe

Context: token merging speeds up the UNet at a ratio of 0.3-0.5. Decision: vendored implementation in `backend/misc/tomesd.py` (inherited from Forge), applied via `apply_token_merging` (`sd_models.py:456`), options `token_merging_ratio*`. Consequence: no external runtime dependency; the `tomesd==0.1.3` entry in requirements is dead weight — remove it.

## ADR-010 — Persistent SYCL kernel cache

Context: every launch re-JITed kernels — slow startup and slow first generation. Decision: `SYCL_CACHE_PERSISTENT=1` + `ONEDNN_PRIMITIVE_CACHE_CAPACITY=1024` in `webui.py`. Consequence: warm launches are fast; the cache invalidates itself on a driver upgrade.

---

## PENDING decisions

| # | Question | Options | Note |
|---|---|---|---|
| P-1 | Xe-Diffusion.cpp bridge | Arc-Forge calling `sd-cli` (stable-diffusion.cpp) via subprocess for low-VRAM GGUF mode vs. keeping everything in torch | Xe-Diffusion.cpp today is a vanilla clone with no original code; a bridge would give GGUF/4GB support with no fork maintenance cost |
| P-2 | Fate of deep_cache.py | Reimplement with deep low-res blocks vs. delete the module + tests | See ADR-008 |
| P-3 | INT8 NNCF | Quantize the UNet on the OV path (NNCF weight compression) — once the OV path stabilizes | Gap (c) of the suite |
| P-4 | /v1/images | OpenAI-compatible endpoint over the existing queue vs. an external proxy | Gap (f); align with the rest of the Arc Suite |
| P-5 | Dependency pinning | `openvino`, `optimum-intel`, `torch` are unpinned today | The build is not reproducible |
| P-6 | vae_cache | Wire it into live-preview (the only case with a real hit) vs. remove it | Off by default today, pure overhead if enabled |
