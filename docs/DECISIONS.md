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

## ADR-014 — OV vale a pena p/ SDXL em Arc: SIM com INT8, NÃO com FP16 (12GB) — e2e REAL medido

Contexto: ADR-012 deixou o caminho OV provado só por unit test host-side. Este sprint RODOU fim-a-fim em B580 real. Achados:

**(0) O checkpoint `perfectdeliberate_v50A` é SDXL, não SD1.5.** Header safetensors tem `conditioner.embedders.1` (OpenCLIP bigG) + `label_emb` (time embed SDXL) + sem `cond_stage_model`. Todo o STATE/BENCHMARKS anterior rotulou errado como "SD1.5". O baseline "5.93 it/s SD1.5 512x512" é SDXL@512 (mesmo checkpoint/settings → comparação ainda válida, só o rótulo estava errado).

**(1) O `_export_ir` shipping não rodava headless — 3 bugs consertados:**
- `load_safety_checker=False` no `from_single_file` NÃO pula o safety checker no diffusers >=0.30 (guard é `if load_safety_checker is not None`); passar *False* dispara o download do CompVis safety-checker e crasha. Fix: não passar o kwarg.
- SDXL fp32 (~13GB) dá `MemoryError` no `save_pretrained` num box de 32GB (com o build llama consumindo RAM). Fix: carregar em fp16 + liberar o pipe diffusers ANTES do export OV (os dois grafos não coexistem mais na RAM).
- `load_in_8bit` default = True p/ modelos >1B params no optimum-intel → o export "FP16" saía JÁ comprimido INT8 (unet .bin 2.57GB, não 5.8GB), e o `_ensure_int8_ir` falhava ("model already optimized"). Fix: `export=True, load_in_8bit=False` p/ o IR base ser FP16 de verdade (unet 5.8GB); INT8 é IR separado via `_ensure_int8_ir`.

**(2) O wrapper não rodava contra o runtime OV real — 2 bugs consertados (só aparecem com modelo OV + GPU, não com fake unet):**
- Porta `timestep` do UNet OV é escalar (shape [1]) e faz broadcast no batch; Forge passa `[B]` (cond+uncond → [2]) → GPU plugin rejeita ("model input shape=[1] tensor shape=[2]"). Fix: colapsar p/ [1] (todos os itens do batch têm o mesmo t no sampling padrão).
- optimum devolve `ModelOutput` (OrderedDict) mesmo com `return_dict=False`, com chave `out_sample` (não `sample`) → wrapper caía em `torch.as_tensor(ModelOutput)`. Fix: desempacotar dict-like pelo primeiro valor.

**(3) Opções `openvino_int8` / `openvino_int8_dataset` não existiam no `shared_options.py`** (o código lia via getattr default False → INT8 nunca ligava pela UI/config). Registradas.

Decisão / veredito (B580 12GB, SDXL@512x512/20, Euler a, cfg7, seed12345, mesmo harness headless do baseline):
- **OV INT8 (hybrid: text-enc/VAE torch-XPU + UNet OV) RODA e2e, imagem coerente, SEM perda de qualidade visível vs FP16.** Speedup REAL medido same-session (fresh, warmup=2/repeats=5): torch 3.90 it/s → OV INT8 6.37 it/s = **1.63x** (client-wallclock) / 1.75x (sampling puro). Leitura cool-start chegou a 11.7 it/s (~2x). Absoluto varia com térmico/carga (build llama concorrente); a razão é consistente ~1.6-2x. → **OV INT8 VALE A PENA.**
- **OV FP16 (hybrid) NÃO roda em 12GB: `UR_RESULT_ERROR_DEVICE_LOST` no step 2.** Causa: torch-XPU e OV-GPU têm contabilidade de VRAM separada (Arc-Forge reporta "Free GPU: 11875 MB", cego aos ~5.8GB que o OV já alocou) → overcommit do B580. INT8 (unet 2.57GB) cabe e roda estável; FP16 (unet 5.8GB) + stack torch estoura os 11.8GB. Standalone all-OV FP16 (sem stack torch competindo) roda a 15 it/s — logo o UNet FP16 em si é são; o problema é coexistência de VRAM. → **FP16 não é viável no hybrid em 12GB; use INT8.**

Consequência: INT8 vira o modo OV recomendado em Arc 12GB (cabe + ~1.6-2x + zero perda de qualidade + metade da VRAM do UNet). FP16 fica pro caso all-OV ou GPU maior. Pendências: (a) contabilizar a alocação OV no memory_management p/ FP16 hybrid não dar device-loss (hoje o loader ainda constrói o UNet torch e sobrescreve com o OV — dobro de VRAM temporário, agrava; STATE #2); (b) SDXL time_ids em 512 usa [512,512,...] — SDXL foi treinado em 1024, imagem 512 sai coerente mas fora do sweet-spot.

## ADR-015 — VRAM real medida + OV INT4: vale como opção (empata/supera INT8, ~1GB a menos)

Contexto: ADR-014 provou INT8 mas deixou 2 buracos: (a) a VRAM TOTAL real do caminho OV nunca foi medida (`vram_pico=n/d`, `/sdapi/v1/memory` só reporta `cuda`); (b) INT4 nunca testado. Este sprint mediu ambos em B580 real (GPU ociosa/fria, baseline desktop ~1.3GB — sem build concorrente desta vez, por isso o absoluto de it/s desta sessão é ~2x o da ADR-014; it/s deriva com térmico/carga, a razão A/B same-session é o que vale).

**(1) Instrumentação de VRAM — 2 fontes, porque nenhuma sozinha basta:**
- `/sdapi/v1/memory` ganhou ramo `xpu` (`torch.xpu.max_memory_allocated`/`reset_peak_memory_stats`, `?reset=1` zera). Mas conta **só o alocador torch** (VAE + text encoders + latentes). **O UNet OV roda pelo runtime Level-Zero do OpenVINO, invisível ao alocador torch.**
- Contadores WDDM do Windows (`GPU Process/Adapter Memory\Dedicated Usage`) são **inúteis no Arc**: mostram ~8MB com 2.3GB alocados (memória de compute Level-Zero não é rastreada por WDDM).
- **Verdade do device:** `torch.xpu.mem_get_info()` (free/total globais do driver) amostrado 20Hz de um processo separado durante a geração → pega TUDO (torch + pipeline OV + kernels + baseline). Device total B580 = 11875.6 MB.

**(2) VRAM total REAL do caminho OV INT8 = ~9.6 GB @512** (pico device 9566/11876MB; ~8.2GB líquido do baseline desktop). É ALTO porque o hybrid carrega a **pipeline OV inteira** (2 text enc + 2 VAE + UNet) na GPU **enquanto** o torch também segura text enc + VAE (dobra — STATE #2). Explica o device-loss do FP16 e o headroom apertado.

**(3) Headroom / teto (INT8):** 512 deixa ~2.3GB livre; 768 ~0.9GB; **1024x1024 (nativo SDXL) é o TETO** — pico 11461/11876MB, só 415MB livre. >1024 faz OOM/DEVICE_LOST. O modelo vai **até 1024** no INT8 hybrid num 12GB.

**(4) INT4 (`OVWeightQuantizationConfig(bits=4, group_size=64, ratio=1.0)`, IR separado `<hash>_int4`, quant one-time 96s, unet .bin 1470MB):**
- VRAM@512 = 8605MB vs INT8 9566MB → **economiza ~960MB reais** (livre no pico 2309→3271MB).
- it/s@512 = **12.60 vs INT8 11.98 → empata/ligeiramente MAIS RÁPIDO, não mais lento.** O caminho é bound por bandwidth de peso no B580, então peso menor ganha do custo de dequant. A intuição "INT4=lento por dequant" NÃO se aplica aqui.
- Qualidade: imagem coerente, sem degradação visível @512 (gato nítido, sem artefato).

Decisão / veredito: **OV INT4 vale a pena como OPÇÃO** em Arc 12GB — empata ou supera o INT8 em velocidade, corta ~1GB de VRAM real, mantém qualidade coerente. Não vira default (INT8 continua o recomendado geral por ser o mais validado e com quant mais "segura"), mas é o modo certo p/ quem precisa de headroom (res/batch maior, margem). Registrada opção `openvino_int4` (precede INT8 quando ambos ligados); `_quantization_config(bits)` e `_ensure_quantized_ir(...,bits)` generalizam INT8/INT4. Não quebra o caminho torch nem o INT8 (IRs distintos e cacheados; testes verdes incl. e2e OV real). Pendência herdada da ADR-014 (dobro de VRAM do hybrid) segue aberta.

## ADR-013 — Deletar deep_cache.py (supersede ADR-008)

Contexto: `backend/xpu/deep_cache.py` estava desligado desde ADR-008 (cacheia blocos OUTER high-res — errado). Reimplementar DeepCache correto (blocos DEEP low-res + validação em hardware) é grande p/ este sprint. Decisão: deletar o módulo + teste ao invés de carregar código não-funcional; remover o hook `_xpu_deepcache` (sempre falso) do `sampling_function.py`. `get_high_resolution_blocks` fica em `architecture.py` como utilitário testado p/ uma futura reimplementação correta. Consequência: menos código morto; DeepCache sai do repo até reimplementação com seleção de bloco correta.

---

## Decisões PENDENTES

| # | Questão | Opções | Nota |
|---|---|---|---|
| P-1 | Ponte Xe-Diffusion.cpp | Arc-Forge chamar `sd-cli` (stable-diffusion.cpp) via subprocess p/ modo low-VRAM GGUF vs manter tudo em torch | Xe-Diffusion.cpp hoje é clone vanilla sem código autoral; ponte daria GGUF/4GB sem custo de manutenção do fork |
| P-2 | Destino do deep_cache.py | ~~Reimplementar vs deletar~~ | RESOLVIDO: deletado (ADR-013) |
| P-3 | INT8 NNCF | Quantizar UNet no caminho OV | RESOLVIDO (ADR-014): rodou e2e em B580, 6.37 it/s (1.63x vs torch same-session), imagem coerente, sem perda de qualidade. INT8 é o modo OV recomendado em Arc 12GB (FP16 hybrid dá device-loss por VRAM). |
| P-7 | INT4 NNCF | Quantizar UNet OV em 4-bit | RESOLVIDO (ADR-015): rodou e2e em B580, INT4@512 = 12.60 it/s (empata/supera INT8 11.98), VRAM real 8605MB (~960MB < INT8), qualidade coerente. Vale como OPÇÃO (`openvino_int4`); INT8 segue default recomendado. |
| P-4 | /v1/images | Endpoint OpenAI-compatible sobre queue existente vs proxy externo | Gap (f); padronizar com resto da Arc Suite |
| P-5 | Pinning de deps | `openvino`, `optimum-intel`, `torch` | PARCIAL: openvino/optimum-intel/nncf pinados; torch fica no install-pytorch-xpu.bat (wheel XPU, não PyPI) |
| P-6 | vae_cache | Wirar no live-preview (único caso com hit real) vs remover | Off por default hoje, overhead puro se ligado |
