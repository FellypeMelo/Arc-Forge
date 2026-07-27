[🇬🇧 English](../en/ROADMAP.md) | 🇧🇷 Português

# ROADMAP — Arc-Forge

Este roadmap é derivado do [STATE.md](../../STATE.md), o log de estado de engenharia do projeto (datado, na raiz do repositório). O STATE.md é a fonte viva e autoritativa — é um log de sessão de trabalho, não um documento estável — então trate o conteúdo abaixo como um snapshot reorganizado em formato de roadmap, não um feed ao vivo. Para o estado atual, leia o STATE.md diretamente.

**Última sincronização com o STATE.md:** 2026-07-09, commit base `57ef2145` (main).

## Estado atual (conforme registrado no STATE.md nessa data)

- Fork do stable-diffusion-webui-forge com camada Intel Arc (`backend/xpu/`). FUNCIONA: gera imagem em Arc B580 real (SD1.5 validado, channels_last 1.73x medido). Testes verdes na última execução registrada até então.
- Stack: PyTorch XPU nativo (NÃO IPEX), Gradio 4.40 UI, FastAPI `/sdapi/v1/*`, diffusers/transformers, OpenVINO opcional via optimum-intel.
- Nesse snapshot: 27 arquivos modificados estavam não commitados (+838/-562), incluindo deleções (modules/intel/*, modules/xpu_specific.py) em favor da atual camada `backend/xpu/`. Esse número de arquivos é um detalhe pontual do STATE.md, não algo reverificado aqui.

## Gap analysis vs. metas da suite

| Meta | Status |
|---|---|
| (a) OpenVINO + cache compilado | PARCIAL — IR exportado cacheado em `models/OpenVINO/<hash>/`; falta `CACHE_DIR` p/ blob compilado (recompila kernels a cada load) |
| (b) SDXL + LoRA + ControlNet | OK no caminho PyTorch XPU. No caminho OpenVINO: quebrado (ver problemas conhecidos abaixo) |
| (c) UNet INT8 via NNCF | FALTA — zero NNCF no repo |
| (d) ToMe token merging | OK — tomesd wired (opts `token_merging_ratio`, `backend/misc/tomesd.py`) |
| (e) Tiled VAE p/ 8GB | OK — auto por GPU (`backend/xpu/config.py`), encode forçado tiled, fallback OOM→tiled, extensão Never-OOM |
| (f) `/v1/images` estilo OpenAI | FALTA — só `/sdapi/v1/txt2img` |

## Problemas conhecidos

1. OpenVINO quebrado fim-a-fim: `OpenVINOTextEncoderWrapper` só tem `forward()`, mas o engine acessa `text_encoder.transformer.text_model.embeddings` (`classic_engine.py:85`) → AttributeError na construção. Zero testes cobrem `openvino.py`.
2. OpenVINO SDXL: wrapper divide `y` errado (passa embedding 1536-dim como time_ids raw [B,6]) — `backend/openvino.py:50-57`. Ignora `control` em silêncio (ControlNet no-op). Carrega pipeline torch inteiro e depois sobrescreve (memória dupla).
3. `backend/xpu/deep_cache.py` órfão: deliberadamente desligado (cacheia blocos errados — ver `sampling_function.py:441`). Código morto + testes.
4. `vae_cache`: off por default, call sites atuais = 100% miss (overhead puro se ligado).
5. Deps sem pin: `openvino`, `optimum-intel`, `torch`. Pillow 9.5.0 velho (CVEs), protobuf 3.20, httpcore 0.15.
6. Dir `MagicMock/` na raiz = mock de teste vazando p/ filesystem.

## Backlog priorizado

1. Commitar WIP (27 arquivos) — risco de perda de trabalho.
2. OpenVINO: consertar text encoder wrapper + time_ids SDXL; `ov_config={"CACHE_DIR": ...}` p/ blob compilado; smoke test (gap a, b-OV).
3. NNCF INT8 no UNet do caminho OV (gap c).
4. Endpoint `/v1/images/generations` estilo OpenAI sobre a queue existente (gap f).
5. Decidir deep_cache: reimplementar com blocos deep low-res ou deletar (+ testes) — ver [DECISIONS.md](DECISIONS.md), ADR-008.
6. Bench formal baseline em [BENCHMARKS.md](BENCHMARKS.md) (B580, SD1.5 + SDXL) — tabela hoje vazia.
7. Pinar openvino/optimum-intel/torch; avaliar bump Pillow.

## Próximas 3 tarefas (no momento do snapshot do STATE.md acima)

1. Commit do WIP em branches lógicos.
2. Fix OV text encoder + time_ids SDXL + CACHE_DIR.
3. Baseline de bench preenchido em BENCHMARKS.md.

## Bloqueios

- Bench e validação SDXL/Flux exigem hardware Arc real (B580 disponível; A750 8GB não testado).
- Decisão pendente: ponte Xe-Diffusion.cpp p/ GGUF low-VRAM — ver [DECISIONS.md](DECISIONS.md), "Decisões pendentes".
