# STATE — Arc-Forge

Atualizado: 2026-07-09 (e2e OV) | branch: opt/audit-sprint-2026-07 | base: 57ef2145 (main)

## Estado atual

- Fork do stable-diffusion-webui-forge com camada Intel Arc (`backend/xpu/`). FUNCIONA: gera imagem em Arc B580 real (channels_last 1.73x medido; checkpoint local `perfectdeliberate_v50A` é **SDXL**, validado torch-XPU E OpenVINO INT8/INT4). Testes verdes: 124 passed, 1 skipped (+2 e2e OV passam em hardware).
- Stack: PyTorch XPU nativo (NÃO IPEX, torch 2.13.0.dev+xpu), Gradio 4.40 UI, FastAPI `/sdapi/v1/*`, diffusers/transformers, OpenVINO opcional via optimum-intel.
- WIP do dono PRESERVADO: commit `7f2b6279` em `main` ("wip: user work-in-progress snapshot before optimization sprint") — 55 arquivos, sem alteração de conteúdo. Trabalho de otimização em branch `opt/audit-sprint-2026-07` (NÃO pushado).

## Sprint 2026-07 — consumido

- **OpenVINO consertado (UNet-only, ADR-012)**: text encoder e VAE ficam torch (mata o AttributeError de `classic_engine.py:85` por construção); SDXL time_ids reconstruídos corretos; ControlNet → erro explícito; CACHE_DIR de blob compilado; INT8 opcional (NNCF via optimum-intel). Opções registradas na UI Arc. 12 unit tests novos.
- **DeepCache deletado (ADR-013)**: módulo órfão + teste removidos; hook morto tirado do sampling_function.
- **MagicMock leak consertado**: guard em extensions.py + backstop no conftest + gitignore. Suite não suja mais o filesystem.
- **Deps pinadas**: openvino==2026.2.1, optimum-intel==2.0.0, nncf==3.2.0; torch documentado (fica no install-pytorch-xpu.bat).
- **OV PROVADO e2e em B580 (ADR-014)**: conversão IR real (SDXL, checkpoint estava mal-rotulado como SD1.5), INT8 rodou fim-a-fim = 6.37 it/s (1.63x vs torch same-session), coerente. FP16 hybrid dá device-loss (VRAM 12GB). Consertados 5 bugs que impediam rodar (safety-checker, OOM fp32 export, load_in_8bit default, timestep escalar, unwrap ModelOutput) + opções INT8 registradas + teste e2e marcado.

## Gap analysis vs metas da suite

| Meta | Status |
|---|---|
| (a) OpenVINO + cache compilado | OK e MEDIDO e2e — CACHE_DIR no `ov_config`; IR + blob compilado cacheados; rodou em B580 (ADR-014). |
| (b) SDXL + LoRA + ControlNet | PyTorch XPU: OK. OpenVINO: UNet-only, RODOU e2e (SDXL — o checkpoint é SDXL, não SD1.5); LoRA/ControlNet não suportados no OV (ControlNet dá erro explícito). |
| (c) UNet INT8 via NNCF | OK e MEDIDO — INT8 rodou e2e em B580: 6.37 it/s (1.63x vs torch same-session), coerente, sem perda de qualidade. É o modo OV recomendado em 12GB (FP16 hybrid dá device-loss por VRAM). ADR-014. |
| (d) ToMe token merging | OK — tomesd wired |
| (e) Tiled VAE p/ 8GB | OK — auto por GPU, encode forçado tiled, fallback OOM→tiled |
| (f) /v1/images estilo OpenAI | FALTA — só `/sdapi/v1/txt2img` |

## Gates de qualidade — status

- **Testes (gate 1): VERDE.** `pytest tests/` → 124 passed, 1 skipped, 0 fail (e2e OV `test_e2e_openvino.py` = 2 passed rodando em XPU real). +2 unit tests OV INT4 (`get_cache_dir` int4, `_quantization_config` bits 4/8). Rodado no venv com torch XPU.
- **Bench (gate 2): VERDE.** Harness headless (`tests/e2e/bench_txt2img.py` + `tests/test_e2e_generation.py`, marker `e2e`). Rodado em B580 real: SDXL@512x512/20 = **5.931 it/s** cold (prior session) / 3.904 sob carga. VRAM pico e SDXL 1024: **MEDIDOS** (ADR-015, ver abaixo).
- **e2e OpenVINO: RESOLVIDO (ADR-014).** Rodou fim-a-fim em B580 real. Número real: **OV INT8 = 6.37 it/s** (same-session, warmup=2/repeats=5) vs **torch = 3.90 it/s** = **1.63x** (client) / 1.75x (sampling); cool-start chegou a 11.7 it/s (~2x). Imagem coerente, INT8 sem perda de qualidade visível. **OV FP16 hybrid dá `UR_RESULT_ERROR_DEVICE_LOST`** em 12GB (overcommit de VRAM: OV UNet 5.8GB + stack torch > 11.8GB). Consertados p/ rodar: `_export_ir` (safety-checker, OOM fp32, `load_in_8bit=False`), wrapper (timestep escalar [1], unwrap ModelOutput), opções `openvino_int8`/`_dataset` registradas. **DESCOBERTA: o checkpoint é SDXL, não SD1.5** (rótulo estava errado em todo o repo). Teste marcado `tests/test_e2e_openvino.py`.
- **VRAM REAL + INT4: MEDIDOS (ADR-015).** Instrumentado `/sdapi/v1/memory` com ramo `xpu` (`torch.xpu.max_memory_allocated`, `?reset=1`) — mas isso é SÓ torch; o UNet OV (Level-Zero) é invisível ao alocador torch E aos contadores WDDM. Verdade do device via `torch.xpu.mem_get_info()` amostrado de fora. **VRAM total REAL do INT8@512 = ~9.6GB** (pico 9566/11876MB; ~8.2GB líquido de baseline). Alto porque o hybrid carrega a pipeline OV INTEIRA na GPU + torch segura VAE/text-enc (dobra, STATE #2). **Teto = 1024x1024** (nativo SDXL): 512 livre ~2.3GB, 768 ~0.9GB, 1024 só 0.4GB; >1024 = OOM. **OV INT4** (`bits=4 group_size=64 ratio=1.0`, IR `<hash>_int4`, quant 96s, unet 1470MB): **12.60 it/s** @512 (empata/supera INT8 11.98 — NÃO mais lento, é bound por bandwidth) + **VRAM 8605MB** (~960MB < INT8) + qualidade coerente. Opção `openvino_int4` (precede INT8). Dados: `tests/e2e/results_ov_vram_int4.json`.

## Problemas conhecidos (restantes)

1. `vae_cache`: off por default, call sites atuais = 100% miss (overhead puro se ligado). Wirar no live-preview OU remover (P-6).
2. OV: caminho torch do UNet é construído pelo loader e depois sobrescrito pelo wrapper OV (dobro de memória temporário do unet na carga). AGRAVANTE do device-loss do FP16 hybrid (ADR-014) — o memory_management não contabiliza a alocação OV. Corrigir p/ FP16 hybrid caber em 12GB. Não corrigido.
3. Pillow 9.5.0 velho (CVEs), protobuf 3.20, httpcore 0.15 — não bumpados (fora do escopo do sprint; risco de quebrar).
4. `benchmark_fp8_breakdown.py` na raiz (microbench solto, sem validação de qualidade FP8).

## Backlog priorizado

1. FP16 hybrid em 12GB: contabilizar alocação OV no memory_management + liberar UNet torch órfão no loader, p/ FP16 caber e não dar device-loss (ADR-014, problema #2).
2. Endpoint `/v1/images/generations` estilo OpenAI sobre a queue existente (gap f, P-4).
3. ~~VRAM pico XPU-aware + SDXL 1024~~ FEITO (ADR-015). Restante: tiled VAE no path OV p/ passar de 1024 sem OOM.
4. Decidir `vae_cache` (P-6): wirar no live-preview vs remover.
5. Avaliar bump Pillow/protobuf/httpcore (CVEs) sem quebrar runtime.

## Próximas 3 tarefas

1. Fix FP16 hybrid VRAM (item 1 backlog) OU default OV → INT8 em GPU <=12GB com warning.
2. Endpoint `/v1/images/generations`.
3. VRAM pico XPU-aware + SDXL 1024.

## Bloqueios

- OV e2e RESOLVIDO (ADR-014). OV FP16 hybrid bloqueado por VRAM em 12GB (device-loss) — INT8/INT4 são os caminhos que rodam.
- SDXL 1024 + VRAM pico: MEDIDOS (ADR-015). Teto do hybrid é 1024x1024 (0.4GB livre); passar disso precisa de tiled VAE no OV ou liberar o UNet torch órfão.
- Decisão pendente: ponte Xe-Diffusion.cpp p/ GGUF low-VRAM (P-1, DECISIONS.md).
