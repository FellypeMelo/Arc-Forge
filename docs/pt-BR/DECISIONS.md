[🇬🇧 English](../en/DECISIONS.md) | 🇧🇷 Português

# DECISIONS — Arc-Forge (ADRs)

Architectural Decision Records documentando as escolhas de engenharia do Arc-Forge (`contexto → decisão → consequência`).

## ADR-001 — Arquitetura Independente Exclusiva para Intel Arc XPU

Contexto: Interfaces genéricas de difusão carregavam múltiplos backends de outros fabricantes e acoplamento monolítico que deixava o boot lento e dificultava automação headless/por agentes. Decisão: Estruturar o Arc-Forge como um estúdio independente XPU-only organizado em `backend/xpu/`, `backend/diffusion_engine/`, `backend/server/` e `rust-ui/`. Consequência: Propriedade limpa do código, boot rápido e controle direto de memória, UI e MCP.

## ADR-002 — PyTorch XPU Nativo, Sem IPEX

Contexto: O IPEX (`intel-extension-for-pytorch`) historicamente atrasava em relação ao PyTorch e gerava dependências frágeis. Decisão: Usar wheels nativos PyTorch XPU (`install-pytorch-xpu.bat` no Windows, `--index-url https://download.pytorch.org/whl/xpu` no Linux). Consequência: Menos dependências e caminho limpo de atualização.

## ADR-003 — Attention Chunked Própria (Guarda de Alocação 4GB)

Contexto: Drivers Intel Arc falham quando uma alocação contígua única ultrapassa 4GB (`compute-runtime#627`). Decisão: `attention_xpu_chunked` executa SDPA em chunks por batch e por sequência de query para GQA, habilitada por padrão. Consequência: Atenção em altas resoluções funciona com overhead mínimo.

## ADR-004 — `channels_last` (NHWC) Ativo por Padrão

Contexto: Throughput de Conv2D na Intel Arc B580 mostrou grande diferença entre NCHW e NHWC. Decisão: Ganho medido de 1.73× (SD 1.5 512×512/20: 6.84s → 3.95s); manter `channels_last` habilitado por padrão em pipelines Conv2D XPU. Consequência: Ganho expressivo em UNets convolucionais.

## ADR-005 — FP16/BF16 por Padrão, FP8 Opt-In

Contexto: Hardware Arc executa FP16/BF16 de forma estável; suporte a FP8 varia por kernel e modelo. Decisão: Manter FP16/BF16 como padrão e FP8 opt-in com fallback automático quando não suportado. Consequência: Estabilidade em primeiro lugar.

## ADR-006 — Tiled VAE: Encode Tiled Forçado, Decode Single-Shot com Fallback OOM

Contexto: Encode em alta resolução estoura 12GB de VRAM, enquanto decode ≤1024px cabe (~4.6GB) e roda 2–3× mais rápido sem tiles. Decisão: Ativar `VAE_ENCODE_ALWAYS_TILED` por perfil de GPU e rodar decode single-shot com fallback automático OOM→tiled em `backend/patcher/vae.py`. Consequência: Velocidade em resoluções padrão sem OOM em 2K–4K.

## ADR-007 — Block Offload Dinâmico Apenas Quando Necessário

Contexto: CPU offload permanente desperdiça banda quando o modelo já cabe na VRAM. Decisão: Ativar staging persistente em memória pinada (`XPUBlockManager`) apenas quando o planner prevê excesso de VRAM. Consequência: DiTs grandes rodam em GPUs de 8GB sem penalizar placas de 12–16GB.

## ADR-008 — Cache Persistente de Kernels SYCL / oneDNN

Contexto: Recompilar kernels SYCL a cada execução deixava o boot e a primeira geração lentos. Decisão: Definir `SYCL_CACHE_PERSISTENT=1`, `SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMAND_LISTS=1` e `ONEDNN_PRIMITIVE_CACHE_CAPACITY=1024` antes de importar `torch` em `server.py`. Consequência: Inicializações quentes rápidas.

## ADR-009 — OpenVINO UNet-Only + NNCF INT8/INT4 + `CACHE_DIR` (Opt-In)

Contexto: Envolver text encoders e VAE no OpenVINO quebrava contratos de tensores e recompilava kernels a cada carga. Decisão: Manter CLIP e VAE em torch/XPU e rodar apenas a UNet via OpenVINO com cache em disco `CACHE_DIR` e compressão NNCF INT8/INT4 opcional. Consequência: Throughput medido na B580 em SDXL@512 de 11.98 it/s (INT8) e 12.60 it/s (INT4).

## ADR-010 — Token Merging Integrado (`backend/misc/tomesd.py`)

Contexto: Token merging acelera atenção na UNet em ratios de 0.3–0.5 sem depender de wheel externo `tomesd`. Decisão: Manter implementação autocontida em `backend/misc/tomesd.py`. Consequência: Zero dependência externa em runtime.

## ADR-011 — Remoção de UI Monolítica Legada, CUDA e Caminhos Não-XPU

Contexto: Manter CUDA, xformers, DirectML, MPS, ROCm, IPEX e código de UI legado (~170k LOC) gerava código morto, boot lento e contenção de GIL. Decisão: Remover todos os backends não-XPU e módulos de UI legados; isolar opções e caminhos em `backend/config.py`. Consequência: Base enxuta e previsível XPU+CPU.

## ADR-012 — Gateway Web Rust + UI Liquid Glass Embutida + Worker Python Headless

Contexto: UIs servidas em Python sofriam com boot lento, travamento de GIL durante varredura da galeria e ergonomia limitada para inpainting e caixas de layout do MOSS-Image. Decisão: Rodar Python headless (`server.py` + `backend/server/`) atrás de um binário Rust `axum` (`rust-ui/`) servindo HTML/CSS/JS embutidos, galeria nativa com thumbnails 320px e `WorkerSupervisor`. Consequência: Boot instantâneo, galeria sem travamentos e recuperação automática do worker.

## ADR-013 — Stage Isolation Estrito, VRAM Planner & Receitas Declarativas

Contexto: DiTs grandes e encoders pesados (FLUX T5-XXL, Z-Image Qwen3, MOSS-Image Qwen3.5-9B) não cabem juntos em 8–12GB de VRAM, especialmente em 2K–4K. Decisão: Aplicar eviction sequencial entre estágios (`StageIsolator`), block offload com buffers e prefetch (`XPUBlockManager`), Tiled VAE 1-pass, Tiled Diffusion latente, `PromptEmbeddingCache` e detecção header-only em `models/recipes.toml`. Consequência: Execução previsível em pouca VRAM e download de dependências compartilhadas.

## ADR-014 — Motor MCP Nativo em Rust, Fila FIFO Unificada & `--api-token`

Contexto: Agentes de IA precisam de controle confiável e com baixo consumo de tokens sobre geração, máscaras, comparação, busca de modelos (Civitai + HuggingFace Hub) e presets sem duplicar VRAM nem disputar GPU com a Web UI. Decisão: Embutir servidor MCP JSON-RPC 2.0 (`rust-ui/src/mcp.rs`) com Streamable HTTP (`/mcp`) e `--mcp-stdio`, serializar UI/REST/MCP numa única fila FIFO (`jobs.rs`) com SSE ao vivo e adicionar middleware `--api-token` em tempo constante (`main.rs`). Consequência: Controle total por IA sincronizado ao vivo com o Studio.
