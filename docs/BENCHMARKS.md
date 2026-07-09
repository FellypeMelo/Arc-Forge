# BENCHMARKS

Registro de performance. Preencher a cada mudança relevante de backend/xpu, attention, memória ou OpenVINO.

## Regras

- Sempre 2 runs: warm-up + medida. Reportar a medida.
- Mesma seed, mesmo prompt, mesmo sampler entre comparações.
- VRAM pico via `torch.xpu.max_memory_allocated()` (reset antes do run).
- Regressão >5% em it/s ou VRAM pico bloqueia merge (ver QUALITY.md).

## Schema

| Campo | Descrição | Exemplo |
|---|---|---|
| gpu | Modelo da GPU | Arc B580 |
| driver | Versão driver Intel | 32.0.101.6xxx |
| modelo | Checkpoint + arquitetura | perfectdeliberate_v50A (SD1.5) |
| resolução | WxH | 512x512 |
| steps | Passos de sampling | 20 |
| it/s | Iterações por segundo (run warm) | 5.06 |
| vram_pico | VRAM pico em MB | 4200 |
| data | AAAA-MM-DD | 2026-07-09 |
| commit | Hash curto | 57ef214 |
| flags | Config relevante (channels_last, attention, OV, dtype) | NHWC on, chunked attn, FP16 |

## Resultados

Medido em hardware REAL (B580) via harness headless `tests/e2e/bench_txt2img.py` (client-wallclock, 1 warmup descartado + 3 runs cronometrados, it/s mediana). Modelo `perfectdeliberate_v50A` (SD1.5), Euler a, cfg 7, seed 12345, batch 1. Arc-Forge auto-ligou Native FP8 UNet + channels_last + FP16. GPU ociosa antes do bench (`torch.xpu.memory_allocated()=0MB`, sem processo concorrente) → contenção zero.

| gpu | driver | modelo | resolução | steps | it/s | gen_time (s) | vram_pico (MB) | repeats | source | data | commit | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Intel Arc B580 | 32.0.101.8860 | perfectdeliberate_v50A (SD1.5) | 512x512 | 20 | **5.931** | 3.372 | n/d (ver nota) | 3 | client-wallclock | 2026-07-09 | 70c5202 | FP8 UNet, NHWC, FP16 |
| Intel Arc B580 | 32.0.101.8860 | perfectdeliberate_v50A (SD1.5) | 512x512 | 30 | 7.051 | 4.255 | n/d (ver nota) | 3 | client-wallclock | 2026-07-09 | 70c5202 | FP8 UNet, NHWC, FP16 |
| Intel Arc B580 | 32.0.101.8860 | perfectdeliberate_v50A (SD1.5) | 768x768 | 20 | 5.123 | 3.904 | n/d (ver nota) | 3 | client-wallclock | 2026-07-09 | 70c5202 | FP8 UNet, NHWC, FP16 |

### Cenário PRIMÁRIO (aceitação do dono): SD1.5 512x512 / 20 steps

- **5.931 it/s** (runs 5.93 / 6.29 / 5.90) — **PASSA aceitação (>=4.0) E target (>=5.0)**. Consistência interna: 20 steps / 3.372s = 5.931 it/s ✓.
- 512x512x30: 7.051 it/s — it/s maior que o de 20 steps porque o overhead fixo por geração (VAE decode + base64) é amortizado em mais passos de sampling.
- 768x768x20: 5.123 it/s — menor que 512 (esperado, 2.25x pixels), ainda >=5.
- Cross-check Forge stdout (~7 it/s sampling puro) confirma que o número client é são e ligeiramente conservador (client inclui VAE decode + base64). O `forge_stdout_its` é mediana agregada do log inteiro, não valor limpo por cenário; client-wallclock é autoritativo.
- Warmup do primeiro gen: 99.98s (load de checkpoint + JIT de kernel XPU), descartado por design; warmups de troca de shape depois são rápidos (4-6s).

### Nota VRAM

`vram_pico` = n/d em todos os cenários. Causa: o `/sdapi/v1/memory` stock só reporta sob a chave `cuda`, gated em `torch.cuda.is_available()=False` no torch-XPU nativo (log do server: "Torch not compiled with CUDA enabled, memory monitor disabled"; endpoint retorna `{cuda:{error:'unavailable'}}`, sem chave `xpu`). Não capturável cross-process pelo `xpu_mem_probe` (server é processo separado). Pendente: rota de memória XPU-aware ou instrumentação in-server (`reset_peak`/read via `torch.xpu.max_memory_allocated()`). Dados brutos em `tests/e2e/results_b580.json`.

## Baseline conhecido (informal, não reproduzido aqui)

- Arc B580, SD1.5 512x512/20 steps: geração warm 6.84s -> 3.95s com channels_last (1.73x), medido em hardware real (ver comentário em `backend/xpu/config.py`). Formalizar na tabela acima na próxima sessão de bench.

## Sprint opt/audit-2026-07 — status de bench

- **Caminho torch/XPU: MEDIDO (ver tabela acima).** Harness headless `tests/e2e/bench_txt2img.py` roda geração real em B580; primário SD1.5 512x512/20 = 5.931 it/s, passa aceitação (>=4) e target (>=5). Gate 2 (bench formal torch) RESOLVIDO para SD1.5. O baseline informal (5.06 it/s só channels_last) foi superado com FP8 UNet ligado.
- **Bench formal SD1.5: FEITO.** Harness headless existe e coleta no pytest (`tests/test_e2e_generation.py`, marker `e2e`). PENDENTE ainda: SDXL 1024 tiled VAE e VRAM pico (rota XPU-aware, ver nota VRAM).
- **OpenVINO / INT8 PENDENTE:** speedup do UNet OV (FP16 e INT8) vs torch NÃO medido — precisa conversão IR + geração e2e em B580. Não estimar sem medir (regra: só número medido entra na tabela). Hardware disponível (B580 detectado), checkpoint SD1.5 local (`perfectdeliberate_v50A`).
