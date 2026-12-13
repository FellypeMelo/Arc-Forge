[🇬🇧 English](../en/BENCHMARKS.md) | 🇧🇷 Português

# BENCHMARKS

Registro de performance. Preencher a cada mudança relevante de backend/xpu, attention, memória ou OpenVINO.

## Regras

- Sempre 2 runs: warm-up + medida. Reportar a medida.
- Mesma seed, mesmo prompt, mesmo sampler entre comparações.
- VRAM pico real do dispositivo via `torch.xpu.mem_get_info()` (o alocador PyTorch sozinho não enxerga runtime OpenVINO Level-Zero).
- Regressão >5% em it/s ou VRAM pico bloqueia merge (ver [QUALITY.md](../../QUALITY.md)).

## Resultados Validados em Hardware Real (Arc B580 12GB — Sprint 2026-07)

> Nota: `perfectdeliberate_v50A` foi confirmado como **SDXL** (não SD1.5). Medições com `tests/e2e/bench_txt2img.py`, Euler a, CFG 7, seed 12345, batch 1, 20 steps.

| gpu | modelo | precisão UNet | resolução | steps | it/s (client) | torch pico (MB) | VRAM total REAL pico (MB) | livre no pico (MB) | nota |
|---|---|---|---|---|---|---|---|---|---|
| Arc B580 | perfectdeliberate (SDXL) | torch-XPU FP8/FP16 | 512x512 | 20 | 3.904 (sob carga) / 5.931 (cold) | — | — | — | Baseline same-session |
| Arc B580 | perfectdeliberate (SDXL) | **OV INT8** (NNCF) | 512x512 | 20 | **6.374** (sob carga) / **11.98** (ociosa) | 2373 | **9566** | 2309 | 1.63× vs torch same-session |
| Arc B580 | perfectdeliberate (SDXL) | **OV INT4** (NNCF) | 512x512 | 20 | **12.60** (ociosa) | 2373 | **8605** | 3271 | -961 MB vs INT8 |
| Arc B580 | perfectdeliberate (SDXL) | OV INT8 | 768x768 | 20 | 5.33 | 2935 | 10953 | 922 | OK |
| Arc B580 | perfectdeliberate (SDXL) | OV INT8 | 1024x1024 | 20 | 3.15 | 3721 | 11461 | 415 | Teto 12GB |
| Arc B580 | perfectdeliberate (SDXL) | OV FP16 hybrid | 512x512 | 20 | — | — | — | — | `UR_RESULT_ERROR_DEVICE_LOST` (overcommit VRAM) |

## Baseline conhecido (informal)

- Arc B580, SD1.5 512x512/20 steps: geração warm 6.84s → 3.95s com `channels_last` (1.73×), medido em hardware real.
- Flux, Z-Image, MOSS-Image, 2K–4K Tiled e gateway Rust v2: pendentes de benchmark E2E formal em hardware Arc real.
