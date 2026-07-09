# ARCHITECTURE — Arc-Forge

Fork do stable-diffusion-webui-forge (lllyasviel) com camada XPU própria p/ Intel Arc. Alvo: PyTorch XPU nativo (wheels oficiais). **Não usa IPEX** (decisão — ver DECISIONS.md ADR-002).

## Camadas

```
webui.py (env tuning SYCL/oneDNN) 
  └─ modules/ ........... UI Gradio 4.40 + API FastAPI (/sdapi/v1/*) + processing
       └─ backend/ ...... engine Forge: loader, diffusion_engine, patcher, sampling
            ├─ backend/xpu/ ....... camada Intel Arc (própria do fork)
            └─ backend/openvino.py  caminho alternativo de inferência (opt-in)
```

## Componentes

### Núcleo Forge (upstream, adaptado)
- `backend/loader.py` — `forge_loader()`: detecta arquitetura do checkpoint (huggingface_guess), monta componentes HF, despacha p/ engine via `matched_guesses` (loader.py:618-620). Hook OpenVINO em loader.py:547-575.
- `backend/diffusion_engine/` — sd15, sd20, sdxl, sd35, flux, chroma, z_image (Z-Image + Qwen text encoding, adição recente).
- `backend/patcher/` — lora.py, controlnet.py, vae.py (tiled scale + escada de recuperação OOM "[Arc-Forge Recovery]" vae.py:154-168), unet.py.
- `backend/memory_management.py` — estados de VRAM (NORMAL/LOW/NO_VRAM), load/unload de modelos. Pontos Arc: auto-config na importação (L146-172), block offload XPU (L885-893), channels_last (L897+).
- `backend/sampling/sampling_function.py` — loop de denoise; limpa VAE cache no prepare (L435-447).
- `modules/api/api.py` — API A1111-style `/sdapi/v1/txt2img`, `/sdapi/v1/img2img`, etc. **Não existe** endpoint OpenAI-compatible.
- `extensions-builtin/` — sd_forge_lora, sd_forge_controlnet, sd_forge_multidiffusion (tiled diffusion), sd_forge_neveroom (força NO_VRAM + VAE_ALWAYS_TILED).
- `backend/misc/tomesd.py` — ToMe **vendorizado** (TomePatcher). Aplicado por `modules/sd_models.py:apply_token_merging()` (L456) chamado em processing.py (txt2img/hires/img2img). Pacote pip `tomesd` do requirements não é usado.

### Camada Arc (`backend/xpu/`)
| Arquivo | Papel |
|---|---|
| `device.py` | Detecção de GPU Arc (modelo, VRAM) |
| `config.py` | Tabela por GPU (B580…A310): vram_mode, vae_tiled, inference_memory; dtype ótimo (FP16/FP8 experimental); flags globais (native attention, channels_last) |
| `attention.py` | SDPA chunked — contorna limite de alocação única de 4GB do driver Arc (chunk por batch; por seq quando GQA/Flux) |
| `block_manager.py` | Offload por bloco JIT (pinned staging buffers) — só ativa quando modelo não cabe na VRAM (memory_management.py:885) |
| `architecture.py` | Fonte única de reconhecimento de blocos UNet/MMDiT (usado por block_manager; `get_high_resolution_blocks` fica como utilitário testado p/ futura reimplementação de DeepCache) |
| `vae_cache.py` | Cache exato (MD5) de tiles VAE decodificados — **wired mas off por default** (call sites atuais nunca acertam o cache) |
| `memory.py` | free memory / stats / empty_cache p/ XPU |
| `safety.py`, `stats.py` | guardas e telemetria |

### Camada OpenVINO (`backend/openvino.py`, opt-in via `openvino_enable`)
- **Substitui SÓ o UNet** (ADR-012). VAE e text encoder ficam torch/XPU. Converte checkpoint → diffusers pipeline → IR OpenVINO (one-time), cacheado em `models/OpenVINO/<sha256>/`; loader sobrescreve só `huggingface_components['unet']` (loader.py:573-575).
- `OpenVINOUNetWrapper` (torch.nn.Module) delega o forward ao runtime OV e expõe o contrato KModel/UnetPatcher (`storage_dtype`/`computation_dtype`, `*_device`). SDXL: reconstrói os 6 time_ids crus `[h,w,crop_top,crop_left,h,w]` do tamanho do latente + crop das opts, `text_embeds=y[...,:1280]`. ControlNet → `NotImplementedError` explícito. `ov_config={"CACHE_DIR": <hash>/ov_compiled_cache}` persiste os kernels compilados.
- INT8 opcional (`openvino_int8`): `OVWeightQuantizationConfig(bits=8[, dataset])` (NNCF), IR INT8 cacheado em `models/OpenVINO/<sha256>_int8/`.
- Limitações: LoRA/ControlNet não atravessam o UNet compilado; reconstrução de time_ids é exata p/ txt2img/img2img padrão (original==target), edge case quando original≠target. Cobertura: `tests/test_openvino_wrapper.py` testa a lógica host-side; validação e2e de geração + bench de it/s em B580 = gate pendente (STATE.md).

### UI Arc
- `scripts/arc_settings.py` — seção "Intel Arc" nas Settings: precision mode (FP16/FP8), headroom, native attention, VAE cache, channels_last. Empurra p/ `backend/xpu/config.py` via callbacks (quebra dependência circular backend↔modules).

## Fluxo de dados (txt2img)

```
UI/API → modules/processing.py
  → apply_token_merging (ToMe, se ratio>0)
  → sampling_prepare: load_models_gpu (memory_management decide residência;
      XPU: block offload se não couber; channels_last em convs)
  → loop de sampling: UNet fwd
      → attention: se XPU+nativo → attention_xpu_chunked (respeita 4GB)
      → (OpenVINO on: fwd delega ao runtime OV)
  → VAE decode (backend/patcher/vae.py)
      → single-shot; OOM → escada: cache clear → tiled → tiled 32x32
      → encode em Arc <16GB: sempre tiled (VAE_ENCODE_ALWAYS_TILED)
  → imagem → modules/images.py (save + metadata)
```

## Boot

`webui.py` seta env SYCL/oneDNN (kernel cache persistente `SYCL_CACHE_PERSISTENT=1`, immediate command lists) ANTES de importar torch → `initialize_forge()` → `initialize.initialize()` → Gradio + FastAPI. Auto-config Arc roda na importação de `memory_management` (detecta GPU, aplica vae_tiled/vram_mode).

## Testes

`tests/` — unit tests com mocks (rodam sem GPU): test_xpu_config, test_xpu_attention, test_xpu_block_manager, test_xpu_architecture, test_openvino_wrapper (lógica do caminho OV), e testes de utils herdados. Nenhum teste de integração/geração real. Suite: 120 passed, 1 skipped (2026-07).
