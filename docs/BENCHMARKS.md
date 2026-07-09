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

| gpu | driver | modelo | resolução | steps | it/s | vram_pico (MB) | data | commit | flags |
|---|---|---|---|---|---|---|---|---|---|
| _(vazio — preencher)_ | | | | | | | | | |

## Baseline conhecido (informal, não reproduzido aqui)

- Arc B580, SD1.5 512x512/20 steps: geração warm 6.84s -> 3.95s com channels_last (1.73x), medido em hardware real (ver comentário em `backend/xpu/config.py`). Formalizar na tabela acima na próxima sessão de bench.

## Sprint opt/audit-2026-07 — status de bench

- **Caminho torch/XPU: NÃO medido, mas sem risco de regressão.** As mudanças do sprint não tocam o hot path de geração torch: OpenVINO é off por default; a única edição em `sampling_function.py` removeu um `hasattr(..., '_xpu_deepcache')` que era sempre falso (DeepCache nunca ligado). Logo o baseline informal acima continua válido.
- **Bench formal PENDENTE (gate 2):** o repo não tem harness headless de geração (só `benchmark_fp8_breakdown.py`, microbench de `F.linear` FP16/FP8). Preencher a tabela exige o smoke manual em GPU (QUALITY.md gate 3): txt2img SD1.5 512x512/20 + SDXL 1024 tiled VAE, anotar it/s + `torch.xpu.max_memory_allocated()`.
- **OpenVINO / INT8 PENDENTE:** speedup do UNet OV (FP16 e INT8) vs torch NÃO medido — precisa conversão IR + geração e2e em B580. Não estimar sem medir (regra: só número medido entra na tabela). Hardware disponível (B580 detectado), checkpoint SD1.5 local (`perfectdeliberate_v50A`).
