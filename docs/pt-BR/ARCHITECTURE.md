[🇬🇧 English](../en/ARCHITECTURE.md) | 🇧🇷 Português

# ARCHITECTURE — Arc-Forge

Fork do stable-diffusion-webui-forge (lllyasviel) com camada XPU própria p/ Intel Arc. Alvo: PyTorch XPU nativo (wheels oficiais). **Não usa IPEX** (decisão — ver [DECISIONS.md](DECISIONS.md), ADR-002).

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
| `architecture.py` | Fonte única de reconhecimento de blocos UNet/MMDiT (usado por block_manager e deep_cache) |
| `vae_cache.py` | Cache exato (MD5) de tiles VAE decodificados — **wired mas off por default** (call sites atuais nunca acertam o cache) |
| `deep_cache.py` | DeepCache — **deliberadamente desligado** (implementação cacheia blocos externos, não os profundos; ver sampling_function.py:441-447) |
| `memory.py` | free memory / stats / empty_cache p/ XPU |
| `safety.py`, `stats.py` | guardas e telemetria |

### Camada OpenVINO (`backend/openvino.py`, opt-in via `openvino_enable`)
- Converte checkpoint → diffusers pipeline → IR OpenVINO, cacheado em `models/OpenVINO/<sha256>/`.
- Substitui unet/vae/text_encoder por wrappers torch.nn.Module que delegam ao runtime OV (loader.py:573-575).
- Limitações estruturais (estado 2026-07): **provável crash fim-a-fim** — `OpenVINOTextEncoderWrapper` só tem `forward()`, mas `ClassicTextProcessingEngine` acessa `text_encoder.transformer.text_model.embeddings` (classic_engine.py:85) → AttributeError na construção do engine. LoRA/ControlNet **não atravessam** os wrappers (patches Forge são sobre pesos torch, `control` é ignorado). Wrapper SDXL divide `y` em text_embeds(1280)+time_ids — mas `y` no Forge é pooled+time-embedding Fourier (1536-dim), não raw time_ids [B,6] que o UNet diffusers/OV espera. Cache é de IR exportado, **não** de blob compilado (sem `CACHE_DIR` do runtime OV). Caminho torch é carregado inteiro e depois sobrescrito (memória em dobro na carga). Zero testes cobrem openvino.py.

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

`tests/` — unit tests com mocks (rodam sem GPU): test_xpu_config, test_xpu_attention, test_xpu_block_manager, test_xpu_deep_cache, test_xpu_architecture, e testes de utils herdados. Nenhum teste de integração/geração real.
