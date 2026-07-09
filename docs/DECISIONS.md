# DECISIONS — Arc-Forge (ADRs)

ADRs retroativos: decisões já visíveis no código. Formato curto: contexto → decisão → consequência.

## ADR-001 — Fork do Forge, não app novo

Contexto: precisava de SD completo (UI, LoRA, ControlNet, extensões) em Arc. Decisão: fork do stable-diffusion-webui-forge; camada Arc isolada em `backend/xpu/`. Consequência: herda tudo do ecossistema; custo = rebase difícil contra upstream.

## ADR-002 — PyTorch XPU nativo, sem IPEX

Contexto: IPEX (intel-extension-for-pytorch) historicamente frágil e atrasado vs torch release. Decisão: wheels nativos torch XPU (stable ou nightly via `install-pytorch-xpu.bat`); env vars IPEX deliberadamente omitidas (`webui.py:6-8`). Consequência: menos deps, upgrade path limpo; perde kernels IPEX específicos.

## ADR-003 — Attention chunked própria (limite 4GB)

Contexto: driver Arc não aloca bloco único >4GB (compute-runtime#627). Decisão: `attention_xpu_chunked` — SDPA em chunks por batch; GQA chunk por query-sequence. Default ON, toggle só p/ debug. Consequência: resoluções altas funcionam; leve overhead quando chunking dispara.

## ADR-004 — channels_last (NHWC) default ON

Contexto: dúvida sobre regressão em B580. Decisão: medido em hardware real — 1.73x mais rápido (SD1.5 512x512/20: 6.84s→3.95s), correto. Default ON; toggle p/ SDXL/Flux não validados. Consequência: ganho grande em conv; risco residual em arquiteturas não testadas.

## ADR-005 — FP16 default, FP8 opt-in

Contexto: Arc rende bem em FP16/BF16; FP8 experimental. Decisão: `arc_precision_mode` default "Auto (FP16)", "FP8 (Turbo)" opt-in B580+ com fallback se torch sem float8. Consequência: estabilidade primeiro; FP8 tem microbench solto (`benchmark_fp8_breakdown.py`) mas sem validação de qualidade.

## ADR-006 — Tiled VAE: encode-only forçado, decode com fallback

Contexto: encode high-res estoura 12GB; decode ≤1024px cabe (~4.6GB) e single-shot é 2-3x mais rápido que tiled. Decisão: `VAE_ENCODE_ALWAYS_TILED` por config de GPU; decode single-shot com fallback OOM→tiled em `backend/patcher/vae.py`. Consequência: velocidade sem OOM.

## ADR-007 — Block offload só quando não cabe

Contexto: versão antiga ativava offload em NORMAL_VRAM — overhead por zero benefício. Decisão: só ativa quando `model_gpu_memory_when_using_cpu_swap != -1` (`memory_management.py:885`). Staging pinned-memory persistente por parâmetro. Consequência: modelos grandes rodam em 8GB; sem custo quando cabe.

## ADR-008 — DeepCache desligado de propósito (SUPERSEDIDO por ADR-013)

Contexto: implementação atual cacheia blocos OUTER high-res — economiza quase nada, degrada qualidade, dessincroniza samplers 2ª ordem. Decisão: não habilitar (`sampling_function.py:441`); código mantido p/ reimplementação futura com blocos deep. Consequência: código morto no repo até decisão. Estado 2026-07: módulo deletado — ver ADR-013.

## ADR-009 — OpenVINO como caminho opcional, off por default

Contexto: OV pode acelerar em Intel, mas integração com pipeline Forge (LoRA/CN/patches) é invasiva. Decisão: flag `openvino_enable` (default off); IR cacheado por sha256 em `models/OpenVINO/`. Consequência: caminho experimental isolado; LoRA/ControlNet não funcionam nele. Estado 2026-07: REVISADO por ADR-012 — OV agora substitui SÓ o UNet (não mais vae/text_encoder); text encoder AttributeError e SDXL time_ids corrigidos; CACHE_DIR de blob compilado adicionado; opções registradas na UI Arc. Falta validação e2e + bench (STATE.md).

## ADR-011 — ToMe vendorizado

Contexto: token merging acelera UNet em ratio 0.3-0.5. Decisão: implementação vendorizada em `backend/misc/tomesd.py` (herdada do Forge), aplicada via `apply_token_merging` (`sd_models.py:456`), opts `token_merging_ratio*`. Consequência: sem dependência externa em runtime; `tomesd==0.1.3` no requirements é peso morto — remover.

## ADR-010 — Cache persistente de kernel SYCL

Contexto: cada launch re-JITava kernels — startup e 1ª geração lentos. Decisão: `SYCL_CACHE_PERSISTENT=1` + `ONEDNN_PRIMITIVE_CACHE_CAPACITY=1024` em `webui.py`. Consequência: launches quentes rápidos; cache invalida sozinho em upgrade de driver.

## ADR-012 — OpenVINO substitui SÓ o UNet (+ INT8 opcional)

Contexto: substituir unet+vae+text_encoder por wrappers OV quebrava fim-a-fim. O text encoder OV não tem `.transformer` que o `ClassicTextProcessingEngine` roda em torch (hidden states por camada p/ clip-skip, troca de token_embedding p/ textual inversion, final_layer_norm, text_projection) → AttributeError em `classic_engine.py:85`. O VAE OV (encode/decode cru) não satisfaz o contrato do `backend/patcher/vae.py` (process_in/out, tiled decode, escada OOM Arc). Decisão: OV entrega SÓ `unet` no loader; VAE e text encoder ficam torch/XPU. UNet é ~95% do compute, então o ganho é preservado sem quebrar o resto. Correções junto: (a) SDXL time_ids — o wrapper passava `y[...,1280:]` (embedding Fourier 1536-dim) como `time_ids`, mas o UNet diffusers/OV espera os 6 time_ids crus e recomputa o Fourier internamente; agora reconstrói `[h,w,crop_top,crop_left,h,w]` do tamanho do latente + crop das opts, e `text_embeds = y[...,:1280]`; (b) ControlNet → `NotImplementedError` explícito (não no-op); (c) `ov_config={"CACHE_DIR": ...}` p/ persistir blob compilado (antes só IR cacheado, recompilava kernels a cada load); (d) INT8 opcional via `OVWeightQuantizationConfig(bits=8)` (NNCF weight-compression, IR INT8 cacheado em `<hash>_int8`). Consequência: SD1.5 OV coerente e sem crash; SDXL corrigido na lógica (reconstrução exata p/ txt2img padrão; original≠target é edge case documentado). Limite: LoRA/ControlNet não atravessam o UNet compilado. Pendente: validação e2e de geração em B580 + bench de it/s (ver STATE.md).

Nota: ponte ArcKit (`python/arckit/quantize.py`) é stub `NotImplementedError` (TODO P1), então INT8 usa direto o caminho suportado do optimum-intel (`quantization_config`), não a ponte.

## ADR-013 — Deletar deep_cache.py (supersede ADR-008)

Contexto: `backend/xpu/deep_cache.py` estava desligado desde ADR-008 (cacheia blocos OUTER high-res — errado). Reimplementar DeepCache correto (blocos DEEP low-res + validação em hardware) é grande p/ este sprint. Decisão: deletar o módulo + teste ao invés de carregar código não-funcional; remover o hook `_xpu_deepcache` (sempre falso) do `sampling_function.py`. `get_high_resolution_blocks` fica em `architecture.py` como utilitário testado p/ uma futura reimplementação correta. Consequência: menos código morto; DeepCache sai do repo até reimplementação com seleção de bloco correta.

---

## Decisões PENDENTES

| # | Questão | Opções | Nota |
|---|---|---|---|
| P-1 | Ponte Xe-Diffusion.cpp | Arc-Forge chamar `sd-cli` (stable-diffusion.cpp) via subprocess p/ modo low-VRAM GGUF vs manter tudo em torch | Xe-Diffusion.cpp hoje é clone vanilla sem código autoral; ponte daria GGUF/4GB sem custo de manutenção do fork |
| P-2 | Destino do deep_cache.py | ~~Reimplementar vs deletar~~ | RESOLVIDO: deletado (ADR-013) |
| P-3 | INT8 NNCF | Quantizar UNet no caminho OV | PARCIAL: implementado via `OVWeightQuantizationConfig` (ADR-012), gated + unit-tested; falta bench de speedup |
| P-4 | /v1/images | Endpoint OpenAI-compatible sobre queue existente vs proxy externo | Gap (f); padronizar com resto da Arc Suite |
| P-5 | Pinning de deps | `openvino`, `optimum-intel`, `torch` | PARCIAL: openvino/optimum-intel/nncf pinados; torch fica no install-pytorch-xpu.bat (wheel XPU, não PyPI) |
| P-6 | vae_cache | Wirar no live-preview (único caso com hit real) vs remover | Off por default hoje, overhead puro se ligado |
