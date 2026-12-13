🇬🇧 English | [🇧🇷 Português](../pt-BR/BENCHMARKS.md)

# BENCHMARKS

Performance log. Update on every relevant change to `backend/xpu/`, attention, memory management, or OpenVINO.

## Rules

- Always 2 runs: warm-up + measured run. Report the measured run.
- Same seed, prompt, and sampler across comparisons.
- Measure true device peak VRAM via `torch.xpu.mem_get_info()` (PyTorch allocator counters alone do not see OpenVINO Level-Zero allocations).
- Any >5% regression in it/s or peak VRAM blocks merge (see [TESTING.md](TESTING.md)).

## Real-Hardware Validated Results (Arc B580 12GB — Sprint 2026-07)

> Note: `perfectdeliberate_v50A` was verified to be **SDXL** (not SD1.5). Measured via `tests/e2e/bench_txt2img.py`, Euler a, CFG 7, seed 12345, batch 1, 20 steps.

| gpu | model | UNet precision | resolution | steps | it/s (client) | torch peak (MB) | real device peak VRAM (MB) | free at peak (MB) | note |
|---|---|---|---|---|---|---|---|---|---|
| Arc B580 | perfectdeliberate (SDXL) | torch-XPU FP8/FP16 | 512x512 | 20 | 3.904 (loaded) / 5.931 (cold) | — | — | — | Same-session baseline |
| Arc B580 | perfectdeliberate (SDXL) | **OV INT8** (NNCF) | 512x512 | 20 | **6.374** (loaded) / **11.98** (idle) | 2373 | **9566** | 2309 | 1.63x vs torch same-session |
| Arc B580 | perfectdeliberate (SDXL) | **OV INT4** (NNCF) | 512x512 | 20 | **12.60** (idle) | 2373 | **8605** | 3271 | -961 MB vs INT8 |
| Arc B580 | perfectdeliberate (SDXL) | OV INT8 | 768x768 | 20 | 5.33 | 2935 | 10953 | 922 | OK |
| Arc B580 | perfectdeliberate (SDXL) | OV INT8 | 1024x1024 | 20 | 3.15 | 3721 | 11461 | 415 | 12GB ceiling |
| Arc B580 | perfectdeliberate (SDXL) | OV FP16 hybrid | 512x512 | 20 | — | — | — | — | `UR_RESULT_ERROR_DEVICE_LOST` (VRAM overcommit) |

## Known Informal Baseline

- Arc B580, SD1.5 512x512/20 steps: warm generation 6.84s -> 3.95s with `channels_last` (1.73x), measured on real hardware.
- Flux, Z-Image, MOSS-Image, 2K–4K Tiled, and v2 Rust gateway: formal E2E benchmarks on physical Arc hardware still pending.
