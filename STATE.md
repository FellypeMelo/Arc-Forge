# STATE — Arc-Forge

Atualizado: 2026-07-09 | branch: opt/audit-sprint-2026-07 | base: 57ef2145 (main)

## Estado atual

- Fork do stable-diffusion-webui-forge com camada Intel Arc (`backend/xpu/`). FUNCIONA: gera imagem em Arc B580 real (SD1.5 validado, channels_last 1.73x medido). Testes verdes: 120 passed, 1 skipped.
- Stack: PyTorch XPU nativo (NÃO IPEX, torch 2.13.0.dev+xpu), Gradio 4.40 UI, FastAPI `/sdapi/v1/*`, diffusers/transformers, OpenVINO opcional via optimum-intel.
- WIP do dono PRESERVADO: commit `7f2b6279` em `main` ("wip: user work-in-progress snapshot before optimization sprint") — 55 arquivos, sem alteração de conteúdo. Trabalho de otimização em branch `opt/audit-sprint-2026-07` (NÃO pushado).

## Sprint 2026-07 — consumido

- **OpenVINO consertado (UNet-only, ADR-012)**: text encoder e VAE ficam torch (mata o AttributeError de `classic_engine.py:85` por construção); SDXL time_ids reconstruídos corretos; ControlNet → erro explícito; CACHE_DIR de blob compilado; INT8 opcional (NNCF via optimum-intel). Opções registradas na UI Arc. 12 unit tests novos.
- **DeepCache deletado (ADR-013)**: módulo órfão + teste removidos; hook morto tirado do sampling_function.
- **MagicMock leak consertado**: guard em extensions.py + backstop no conftest + gitignore. Suite não suja mais o filesystem.
- **Deps pinadas**: openvino==2026.2.1, optimum-intel==2.0.0, nncf==3.2.0; torch documentado (fica no install-pytorch-xpu.bat).

## Gap analysis vs metas da suite

| Meta | Status |
|---|---|
| (a) OpenVINO + cache compilado | OK (código) — CACHE_DIR setado no `ov_config`; IR + blob compilado cacheados. Falta bench. |
| (b) SDXL + LoRA + ControlNet | PyTorch XPU: OK. OpenVINO: UNet-only — SDXL time_ids corrigido; LoRA/ControlNet não suportados no OV (ControlNet dá erro explícito). |
| (c) UNet INT8 via NNCF | PARCIAL — `OVWeightQuantizationConfig(bits=8)` gated + unit-tested; speedup não medido. |
| (d) ToMe token merging | OK — tomesd wired |
| (e) Tiled VAE p/ 8GB | OK — auto por GPU, encode forçado tiled, fallback OOM→tiled |
| (f) /v1/images estilo OpenAI | FALTA — só `/sdapi/v1/txt2img` |

## Gates de qualidade — status

- **Testes (gate 1): VERDE.** `pytest tests/ -q` → 120 passed, 1 skipped, 0 fail. Rodado no venv com torch XPU. Sem artefato MagicMock/.
- **Bench (gate 2): VERDE p/ SD1.5.** Harness headless de geração AGORA existe (`tests/e2e/bench_txt2img.py` + teste `tests/test_e2e_generation.py`, marker `e2e`) — lacuna "sem harness headless" RESOLVIDA. Rodado em B580 real: SD1.5 512x512/20 = **5.931 it/s** (passa aceitação >=4 e target >=5), 512x512/30 = 7.051, 768x768/20 = 5.123. Tabela em `docs/BENCHMARKS.md`, dados brutos em `tests/e2e/results_b580.json`. PENDENTE: SDXL 1024 tiled VAE e VRAM pico (rota XPU-aware).
- **e2e OpenVINO: PENDENTE.** Lógica host-side provada por unit tests; geração real via runtime OV em B580 (conversão IR de checkpoint + pipeline completo) não executada nesta sessão — é integração pesada/flaky headless. Precisa: ligar `openvino_enable`, gerar SD1.5, conferir imagem + medir it/s. Checkpoint SD1.5 disponível local (`perfectdeliberate_v50A`).

## Problemas conhecidos (restantes)

1. `vae_cache`: off por default, call sites atuais = 100% miss (overhead puro se ligado). Wirar no live-preview OU remover (P-6).
2. OV: caminho torch do UNet é construído pelo loader e depois sobrescrito pelo wrapper OV (dobro de memória temporário só do unet na carga). Menor; não corrigido.
3. Pillow 9.5.0 velho (CVEs), protobuf 3.20, httpcore 0.15 — não bumpados (fora do escopo do sprint; risco de quebrar).
4. `benchmark_fp8_breakdown.py` na raiz (microbench solto, sem validação de qualidade FP8).

## Backlog priorizado

1. Bench formal em `docs/BENCHMARKS.md`: baseline torch XPU (SD1.5 512x512/20 + SDXL 1024) em B580 — preencher tabela com it/s + VRAM medidos.
2. Validar e2e OpenVINO SD1.5 em B580 (gerar, conferir imagem); depois medir INT8 vs FP16 (gap b-OV, c).
3. Endpoint `/v1/images/generations` estilo OpenAI sobre a queue existente (gap f, P-4).
4. Decidir `vae_cache` (P-6): wirar no live-preview vs remover.
5. Avaliar bump Pillow/protobuf/httpcore (CVEs) sem quebrar runtime.

## Próximas 3 tarefas

1. Baseline de bench torch XPU preenchido em BENCHMARKS.md (SD1.5 + SDXL, B580).
2. Smoke e2e OpenVINO SD1.5 (validar geração) + medir INT8.
3. Endpoint `/v1/images/generations`.

## Bloqueios

- Validação e2e OV exige geração em hardware (B580 disponível). Bench torch SD1.5 já feito via harness headless (`tests/e2e/bench_txt2img.py`); falta SDXL + VRAM pico XPU-aware.
- SDXL/Flux OV não validados (sem checkpoint SDXL local; só SD1.5 `perfectdeliberate_v50A`).
- Decisão pendente: ponte Xe-Diffusion.cpp p/ GGUF low-VRAM (P-1, DECISIONS.md).
