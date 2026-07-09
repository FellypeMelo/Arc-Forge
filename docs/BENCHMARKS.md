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

## OpenVINO — RESOLVIDO e2e em B580 (2026-07-09)

> **Correção de arquitetura:** `perfectdeliberate_v50A` é **SDXL**, não SD1.5 (header safetensors: `conditioner.embedders.1` + `label_emb`, sem `cond_stage_model`). Todas as linhas "SD1.5" acima/abaixo são na verdade **SDXL@512**. Mesmo checkpoint/settings do baseline → comparação válida, só o rótulo estava errado.

Rodado fim-a-fim em B580 real via o mesmo harness (`tests/e2e/bench_txt2img.py`), caminho OV hybrid (text-enc + VAE em torch/XPU, UNet em OpenVINO GPU). Conversão IR one-time: FP16 export 206s (unet .bin 5.8GB), INT8 quant 139s (unet .bin 2.57GB). Cache em `models/OpenVINO/<sha256>{,_int8}`. Dados brutos: `tests/e2e/results_ov_b580.json`.

**Nota de medição honesta:** o sistema estava sob carga/térmico variável (build llama.cpp SYCL concorrente), então o absoluto de it/s DERIVA (o próprio torch caiu de 5.93 cold p/ 3.90 nesta sessão). A comparação justa é **same-session A/B** (torch e OV medidos fresh, back-to-back, mesmo harness warmup=2/repeats=5).

| gpu | modelo | precisão UNet | resolução | steps | it/s (client) | it/s (sampling) | speedup vs torch | resultado | data | commit |
|---|---|---|---|---|---|---|---|---|---|---|
| Arc B580 | perfectdeliberate (SDXL) | torch-XPU FP8/FP16 | 512x512 | 20 | 3.904 | 4.305 | 1.00x (ref same-session) | OK | 2026-07-09 | (este) |
| Arc B580 | perfectdeliberate (SDXL) | **OV INT8** (NNCF) | 512x512 | 20 | **6.374** | 7.52 | **1.63x** / 1.75x sampling | **OK, coerente** | 2026-07-09 | (este) |
| Arc B580 | perfectdeliberate (SDXL) | OV FP16 | 512x512 | 20 | — | — | — | **DEVICE_LOST** (VRAM overcommit) | 2026-07-09 | (este) |
| Arc B580 | perfectdeliberate (SDXL) | OV INT8 (cool-start) | 512x512 | 20 | 11.72 | 14.71 | ~2x (transiente) | OK | 2026-07-09 | (este) |

Referência (NÃO é o caminho Forge — all-OV com static shapes, teto): OV FP16 15.05 it/s, OV INT8 13.76 it/s (ambos coerentes). Prova que o UNet OV FP16 em si é são; o device-loss do FP16 hybrid é coexistência de VRAM (OV 5.8GB + stack torch > 11.8GB do B580), não bug do UNet.

**Veredito:** OV **INT8** vale a pena p/ SDXL@512 em Arc 12GB — ~1.6-2x sobre torch-XPU, cabe na VRAM, sem perda de qualidade visível, metade da VRAM do UNet. OV **FP16** não é viável no hybrid em 12GB (device-loss). Detalhe + fixes em ADR-014.

## OpenVINO — VRAM REAL medida + INT4 (2026-07-09, sessão 2)

GPU OCIOSA/fria antes de medir (`torch.xpu.mem_get_info` used baseline ~1340MB só desktop, sem processo concorrente — ao contrário da sessão 1, que estava sob build llama.cpp). Por isso o **absoluto de it/s desta sessão é ~2x o da sessão 1** (12 vs 6 it/s no INT8@512): it/s deriva com térmico/carga. A comparação justa INT4 vs INT8 é **same-session** (ambos medidos aqui). Dados brutos: `tests/e2e/results_ov_vram_int4.json`.

### Como a VRAM foi medida (2 fontes, honesto)

O `/sdapi/v1/memory` agora tem ramo **XPU** (`torch.xpu.max_memory_allocated`, `?reset=1` zera pico) — mas isso conta **só o alocador torch** (VAE + text encoders + latentes). **O UNet OV roda pelo runtime próprio do OpenVINO (Level-Zero), invisível ao alocador torch.** Os contadores WDDM do Windows (`GPU Process/Adapter Memory\Dedicated Usage`) **também não** enxergam a memória de compute do Arc (mostram ~8MB com 2.3GB alocados). A **verdade do device** vem de `torch.xpu.mem_get_info()` (free/total globais do driver), amostrada de um processo separado durante a geração → pega TUDO (torch + pipeline OV + kernels compilados + baseline desktop). Device total B580 = **11875.6 MB**.

### VRAM real + it/s por resolução (OV hybrid, SDXL, Euler a, cfg7, seed12345, batch1, 20 steps)

| precisão UNet | resolução | it/s (client) | torch pico (MB) | **VRAM total REAL pico (MB)** | livre no pico (MB) | resultado |
|---|---|---|---|---|---|---|
| OV INT8 | 512x512 | **11.98** | 2373 | **9566** | 2309 | OK |
| OV INT8 | 768x768 | 5.33 | 2935 | **10953** | 922 | OK |
| OV INT8 | 1024x1024 | 3.15 | 3721 | **11461** | **415** | OK (teto) |
| OV INT4 | 512x512 | **12.60** | 2373 | **8605** | 3271 | OK, coerente |

Tamanhos de IR (unet .bin): FP16 5803MB → INT8 2575MB → **INT4 1470MB**. Dir total: FP16 7771MB, INT8 3489MB, **INT4 2031MB**. Quant INT4 one-time = **96s** (NNCF, `bits=4 group_size=64 ratio=1.0`). Cache: `models/OpenVINO/<sha256>_int4`.

### (a) VRAM total REAL do INT8 + headroom ("até onde o modelo iria")

- **VRAM total REAL do caminho OV INT8 = ~9.6 GB @512** (pico device 9566/11876MB). Menos o baseline desktop ~1.3GB → **~8.2 GB líquido do caminho**. É ALTO porque o hybrid carrega a **pipeline OV INTEIRA** (2 text encoders + 2 VAEs + UNet) na GPU **enquanto** o torch TAMBÉM segura text encoders + VAE (dobra — ver STATE problema #2). É por isso que o FP16 morre e o headroom é apertado.
- **Headroom / teto:** 512 deixa ~2.3GB livre; 768 só ~0.9GB; **1024x1024 (resolução nativa SDXL) é o TETO** — pico 11461/11876MB, só **415MB livre**. Acima de 1024 (1152/1280) faria OOM/DEVICE_LOST. Ou seja: o modelo vai **até 1024x1024** no INT8 hybrid num B580 12GB; 512→768→1024 todos rodam, 1024 é o limite.

### (b) INT4: economia extra medida

- **VRAM:** INT4@512 = **8605MB** vs INT8 9566MB → **economiza ~960MB reais** (~1GB), consistente com o delta de peso do UNet (2575−1470≈1105MB). Livre no pico sobe 2309→**3271MB**.
- **Velocidade:** **12.60 it/s** vs INT8 11.98 → INT4 **empata / ligeiramente mais rápido** (não mais lento!). Sem penalidade de dequant visível neste Arc+OV: o caminho é **bound por bandwidth de peso**, então peso menor ajuda mais do que o dequant atrapalha.
- **Qualidade:** imagem **coerente, sem degradação visível** @512 (gato nítido, sem corrupção/artefato). PNG em scratchpad; mesma composição/estilo do INT8.

**Veredito (ADR-015):** OV **INT4 vale a pena como opção** em Arc 12GB — **empata ou supera** o INT8 em it/s, **economiza ~1GB de VRAM real**, mantém qualidade coerente. Custo: quant one-time de 96s + ~2GB de cache. Bom p/ quem precisa de headroom (res/batch maior, ou margem). INT4 NÃO é mais lento que INT8 aqui (a intuição "dequant = lento" não se aplica ao regime bandwidth-bound do B580).

## Sprint opt/audit-2026-07 — status de bench

- **Caminho torch/XPU: MEDIDO (ver tabela topo).** Harness headless `tests/e2e/bench_txt2img.py` roda geração real em B580; SDXL@512x512/20 = 5.931 it/s (cold, prior session) / 3.904 (esta sessão, sob carga). Gate 2 (bench formal torch) RESOLVIDO.
- **Bench formal: FEITO.** Harness headless coleta no pytest (`tests/test_e2e_generation.py`, marker `e2e`). PENDENTE: SDXL 1024 tiled VAE e VRAM pico (rota XPU-aware, ver nota VRAM).
- **OpenVINO / INT8: RESOLVIDO (ver seção acima + ADR-014).** OV INT8 hybrid rodou e2e em B580: 6.37 it/s (1.63x vs torch same-session), imagem coerente, sem perda de qualidade. OV FP16 hybrid dá device-loss (VRAM). Teste marcado `tests/test_e2e_openvino.py` (skip sem GPU/OV/IR).
