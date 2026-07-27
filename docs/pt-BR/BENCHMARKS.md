[🇬🇧 English](../en/BENCHMARKS.md) | 🇧🇷 Português

# BENCHMARKS

Registro de performance. Preencher a cada mudança relevante de backend/xpu, attention, memória ou OpenVINO.

## Regras

- Sempre 2 runs: warm-up + medida. Reportar a medida.
- Mesma seed, mesmo prompt, mesmo sampler entre comparações.
- VRAM pico via `torch.xpu.max_memory_allocated()` (reset antes do run).
- Regressão >5% em it/s ou VRAM pico bloqueia merge (ver [QUALITY.md](../../QUALITY.md)).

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
