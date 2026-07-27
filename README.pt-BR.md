[🇬🇧 English](README.md) | 🇧🇷 Português

# Arc-Forge

> Suporte a GPUs Intel Arc para o Stable Diffusion WebUI Forge.

[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE.txt)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](launch.py)
[![Maturity: Alpha](https://img.shields.io/badge/maturity-alpha-orange.svg)](STATE.md)
[![Upstream: Forge](https://img.shields.io/badge/upstream-stable--diffusion--webui--forge-lightgrey.svg)](https://github.com/lllyasviel/stable-diffusion-webui-forge)

Arc-Forge é um fork do [Stable Diffusion WebUI Forge do lllyasviel](https://github.com/lllyasviel/stable-diffusion-webui-forge) que adiciona um caminho de inferência dedicado para GPUs Intel Arc (séries A e B) ao lado do caminho NVIDIA/CUDA já existente. Tudo que você já conhece do Forge — a UI em Gradio, a API REST `/sdapi/v1/*`, LoRA, ControlNet, extensões — continua igual. O que há de novo está quase inteiramente em `backend/xpu/`.

Não existe pipeline de CI nem processo automatizado de release aqui. É um fork mantido por uma única pessoa; trate a estabilidade entre versões de acordo e leia o [STATE.md](STATE.md) antes de depender disso para qualquer coisa não supervisionada.

## Por que este fork existe

O Forge original mira CUDA. Fazer ele rodar bem em Intel Arc exige resolver problemas que quem usa CUDA nunca vê:

- O driver da Arc rejeita qualquer alocação única acima de 4GB ([Intel compute-runtime#627](https://github.com/intel/compute-runtime/issues/627)), o que quebra uma implementação ingênua de scaled-dot-product-attention em qualquer resolução que não seja pequena.
- Placas Arc de consumo vêm com 6-16GB de VRAM, então VAE tiling e offload de pesos em nível de bloco não são extras opcionais — são obrigatórios para o SDXL rodar nas placas menores.
- A extensão própria da Intel para PyTorch, a IPEX, historicamente ficou atrasada em relação aos releases do PyTorch. Arc-Forge mira deliberadamente wheels nativos do PyTorch XPU em vez disso — ver ADR-002 em [docs/pt-BR/DECISIONS.md](docs/pt-BR/DECISIONS.md).

Arc-Forge empacota as soluções para esses problemas como uma camada de detecção de GPU mais um conjunto de workarounds pontuais, para que o resto da stack do Forge (UI, API, extensões, suporte a modelos) possa ser usado sem modificação.

## Arquitetura

```mermaid
flowchart TB
    subgraph Startup
        A["webui-user.bat / webui.sh"] --> B["launch.py"]
        B --> C["webui.py<br/>define SYCL_CACHE_PERSISTENT, ONEDNN_* env vars<br/>antes de importar torch"]
    end
    C --> D["modules_forge.initialize_forge"]
    D --> E["modules/<br/>UI Gradio + API FastAPI /sdapi/v1/*"]
    E --> F["backend/<br/>loader.py, diffusion_engine/ (sd15, sdxl, sd35, flux, chroma, z_image),<br/>patcher/ (lora, controlnet, vae, unet), sampling/"]
    F --> G["backend/xpu/<br/>device.py (detecção de GPU) · config.py (perfil de VRAM/VAE por GPU)<br/>attention.py (SDPA em chunks, seguro p/ limite 4GB) · block_manager.py (offload JIT)<br/>vae_cache.py (conectado, off por padrão) · memory.py · safety.py · stats.py"]
    F -. "opcional, off por padrão" .-> H["backend/openvino.py<br/>caminho optimum-intel — quebrado fim-a-fim, ver ADR-009"]
    F --> I["extensions-builtin/<br/>ControlNet, LoRA, MultiDiffusion, Never-OOM,<br/>preprocessadores (detectron2, midas, ...)"]
```

`backend/xpu/` e o caminho OpenVINO são a contribuição própria deste fork. Todo o resto do diagrama vem herdado do Forge original.

## Instalação rápida

### Windows

```powershell
git clone https://github.com/FellypeMelo/Arc-Forge
cd Arc-Forge
.\webui-user.bat
```

### Linux

```bash
git clone https://github.com/FellypeMelo/Arc-Forge
cd Arc-Forge
./webui.sh
```

O primeiro launch cria um ambiente virtual, instala as dependências e sobe a UI Gradio em `http://127.0.0.1:7860`. O `webui-user.bat` já define `COMMANDLINE_ARGS=--skip-torch-cuda-test --pin-shared-memory --cuda-stream`, que é o que uma máquina XPU sem CUDA precisa para subir. Já o `webui-user.sh` vem com `COMMANDLINE_ARGS` comentado (template original do upstream, sem alteração) — no Linux, descomente a linha e defina as mesmas flags manualmente.

Em runtime, `backend/xpu/device.py` lê o nome do device XPU, casa contra strings conhecidas de modelos Arc, e `backend/xpu/config.py` aplica automaticamente o modo de VRAM e os defaults de VAE tiling daquela GPU — não há passo manual de seleção de GPU.

### Escolhendo a build do PyTorch

```powershell
.\install-pytorch-xpu.bat
```

Instala no `venv`/`.venv` já existente e permite escolher:

| Opção | O que instala |
|---|---|
| **Stable** | `torch`/`torchvision`/`torchaudio` do índice de wheels `xpu` do PyTorch |
| **Nightly** | O mesmo, do índice `nightly/xpu` (`--pre`) |

### Ficou sem memória (OOM)?

Adicione `--always-low-vram` (ou `--always-no-vram --vae-in-cpu` em casos extremos) em `COMMANDLINE_ARGS` no `webui-user.bat`/`webui-user.sh`, ou habilite **Never OOM Integrated -> Enabled for VAE (always tiled)** na UI.

## GPUs suportadas

**Apenas a Arc B580 foi executada e validada em hardware real** — conforme o [STATE.md](STATE.md): "gera imagem em Arc B580 real (SD1.5 validado)". Todas as outras GPUs abaixo têm um perfil de configuração em `backend/xpu/config.py` (modo de VRAM + VAE tiling escolhidos automaticamente pelo modelo detectado), mas **não** foram confirmadas gerando de fato uma imagem naquele hardware; o próprio STATE.md marca a A750 8GB como "não testado", e as demais estão na mesma situação.

| GPU | VRAM | Validação em hardware | Config aplicada automaticamente |
|---|---|---|---|
| **Arc B580** | 12GB | **Validada** — hardware real, SD1.5, testes verdes | `vram_mode=normal`, VAE tiling forçado |
| Arc B570 | 10GB | Não testada em hardware real | `vram_mode=normal`, VAE tiling ligado |
| Arc A770 | 16GB | Não testada em hardware real | `vram_mode=normal`, VAE tiling desligado |
| Arc A750 | 8GB | Não testada em hardware real (STATE.md: "não testado") | `vram_mode=low`, VAE tiling ligado |
| Arc A580 | 8GB | Não testada em hardware real | `vram_mode=low`, VAE tiling ligado |
| Arc A380 | 6GB | Não testada em hardware real | `vram_mode=low`, VAE tiling ligado |
| Arc A310 | 4GB | Não testada em hardware real | `vram_mode=no_vram`, VAE tiling ligado |

"Não testada" quer dizer que o perfil de configuração existe e tem uma justificativa (folga de VRAM, necessidade de tiling), mas não há execução registrada naquela GPU — é um default bem fundamentado, não uma medição. GPUs NVIDIA/CUDA continuam funcionando pelo caminho upstream, sem modificação.

## OpenVINO: experimental e hoje quebrado

Existe um caminho de inferência opcional via `optimum-intel`/OpenVINO (`backend/openvino.py`, flag `openvino_enable`, off por padrão). **Segundo o último estado registrado, ele não funciona fim-a-fim.** Conforme [docs/pt-BR/DECISIONS.md, ADR-009](docs/pt-BR/DECISIONS.md) e o STATE.md:

- O wrapper do text encoder só implementa `forward()`, mas o engine acessa diretamente `text_encoder.transformer.text_model.embeddings` — isso levanta um `AttributeError` antes mesmo da geração começar.
- O caminho SDXL passa um tensor incorreto para `time_ids` (um embedding de 1536 dimensões onde se espera um tensor bruto `[B, 6]`).
- LoRA e ControlNet são no-ops nesse caminho; entradas de `control` são ignoradas silenciosamente.
- Não há cache de kernel compilado (`CACHE_DIR`), então cada load recompila (re-JIT) do zero.
- Não existe cobertura de teste para `backend/openvino.py`.

Não habilite `openvino_enable` esperando uma geração funcional hoje. O caminho PyTorch XPU (o padrão) é o que foi executado com sucesso.

## Resultados verificados

O único número de performance neste repositório é uma medição única, informal e não reproduzida, registrada em [docs/pt-BR/BENCHMARKS.md](docs/pt-BR/BENCHMARKS.md) e referenciada na ADR-004:

> Arc B580, SD1.5, 512x512, 20 steps, geração warm: 6.84s -> 3.95s com layout `channels_last` (NHWC) — um ganho de 1.73x. Medido uma vez em hardware real; **não reproduzido desde então**, e a tabela formal de resultados em docs/pt-BR/BENCHMARKS.md (GPU / driver / modelo / resolução / it/s / pico de VRAM / commit) está com zero linhas preenchidas.

Trate isso como "channels_last ajudou uma vez, em uma placa, em um cenário", não como uma alegação geral de performance. `channels_last` vem ligado por padrão nos caminhos onde foi exercitado; veja a ADR-004 para o toggle caso precise descartá-lo durante um debug.

## Testes e CI

**Não existe pipeline de CI neste repositório** — o Forge original deletou seu diretório `.github/` inteiro (workflows, issue templates, PR template) em 2024, e este fork ainda não restaurou verificações automatizadas. Tudo abaixo é verificado rodando localmente, não por um bot.

```bash
# Testes unitários Python (baseados em mock, sem necessidade de GPU)
python -m pytest tests/ -x -q

# Lint do JS (código da UI)
npm run lint
```

`tests/` tem hoje 19 arquivos: `conftest.py`, 4 testes para funções utilitárias pré-existentes do upstream (`test_util.py`, `test_safe.py`, `test_sanitize_filename.py`, `test_backend_utils.py`) e 14 testes adicionados juntos no commit `wip` do fork, cobrindo a camada XPU e os hot paths de inferência (`test_xpu_config.py`, `test_xpu_device.py`, `test_xpu_block_manager.py`, `test_xpu_deep_cache.py`, `test_xpu_architecture.py`, `test_xpu_stats.py`, `test_xpu_vae_cache.py`, `test_attention_oom_fallback.py`, `test_compute_cond_mark_cache.py`, `test_condition_concat.py`, `test_hotpath_tensor_ops.py`, `test_image_saver_async.py`, `test_memory_management_dtype.py`, `test_unet_timestep_embedding.py`). Todos rodam contra mocks — **nenhum exige uma GPU Arc física, e nenhum gera uma imagem de fato.** Não há testes de integração nem testes de geração real em lugar nenhum do repositório. O próprio [docs/pt-BR/ARCHITECTURE.md](docs/pt-BR/ARCHITECTURE.md) afirma isso diretamente ("Nenhum teste de integração/geração real"). A validação em hardware real é manual e registrada em STATE.md e docs/pt-BR/BENCHMARKS.md, não é garantida por nenhum gate automatizado.

O [QUALITY.md](QUALITY.md) (na raiz) define os gates que uma mudança deve passar (testes verdes, regressão de performance <5% vs. a última linha do BENCHMARKS.md, zero warnings novos, docs atualizados no mesmo changeset, STATE.md mantido atual, funcional em 8GB de VRAM) — hoje isso é auto-verificado, não aplicado por máquina. Ver [docs/pt-BR/TESTING.md](docs/pt-BR/TESTING.md) para os mesmos gates reorganizados na árvore de docs, com instruções de execução.

## Estrutura do projeto

```
Arc-Forge/
├── webui.py, launch.py          # pontos de entrada; env vars definidas antes de importar torch
├── modules/, modules_forge/     # UI Gradio, API /sdapi/v1/*, pipeline de requisições (upstream)
├── backend/
│   ├── loader.py, diffusion_engine/, patcher/, sampling/   # engine de inferência (upstream)
│   ├── xpu/                     # código próprio do Arc-Forge: detecção de GPU, config por
│   │                             GPU, attention em chunks, offload de blocos, cache de VAE
│   └── openvino.py              # caminho OpenVINO opcional (off por padrão, quebrado)
├── extensions-builtin/          # extensões upstream vendorizadas (ControlNet, LoRA, ...)
├── packages_3rdparty/           # pacotes de terceiros vendorizados (ex.: gguf)
├── tests/                       # suíte pytest (19 arquivos, baseados em mock)
├── docs/                        # docs internos bilíngues: docs/en/, docs/pt-BR/ (ver docs/README.md)
├── STATE.md                     # estado atual, backlog, bloqueios (pt-BR, log datado)
└── QUALITY.md                   # quality gates para toda mudança (pt-BR)
```

## Documentação do projeto

A documentação de engenharia própria do Arc-Forge vive em [docs/](docs/README.md), espelhada em inglês e pt-BR com os mesmos nomes de arquivo e estrutura nas duas árvores — comece por [docs/README.md](docs/README.md) para o índice completo.

| Doc | Conteúdo |
|---|---|
| [docs/pt-BR/ARCHITECTURE.md](docs/pt-BR/ARCHITECTURE.md) | Componentes e fluxo de dados |
| [docs/pt-BR/DECISIONS.md](docs/pt-BR/DECISIONS.md) | ADRs — por que XPU nativo e não IPEX, por que o OpenVINO fica off por padrão, etc. |
| [docs/pt-BR/API.md](docs/pt-BR/API.md) | Flags de CLI + referência da API REST (`/sdapi/v1/*`) |
| [docs/pt-BR/BENCHMARKS.md](docs/pt-BR/BENCHMARKS.md) | Metodologia de benchmark e log de resultados |
| [docs/pt-BR/ROADMAP.md](docs/pt-BR/ROADMAP.md) | Gap analysis, problemas conhecidos, backlog priorizado (derivado do STATE.md) |
| [docs/pt-BR/TESTING.md](docs/pt-BR/TESTING.md) | Quality gates e como rodá-los localmente (derivado do QUALITY.md) |

Dois documentos continuam na raiz do repositório, só em português, como as anotações de trabalho vivas do projeto (não espelhados — os docs acima são reorganizações periódicas deles, não substitutos):

| Doc | Conteúdo |
|---|---|
| [STATE.md](STATE.md) | Estado atual, backlog priorizado, bloqueios — log de sessão datado |
| [QUALITY.md](QUALITY.md) | Quality gates para toda mudança |
| [XPU_JOURNAL.md](XPU_JOURNAL.md) | Entradas datadas de aprendizado de engenharia (em inglês) |

## Roadmap

Extraído do próprio backlog do STATE.md, na ordem em que ele lista:

1. Commitar os 27 arquivos de WIP não commitado que antecedem este snapshot (deleções da antiga integração `modules/intel/*`/`modules/xpu_specific.py` em favor de `backend/xpu/`) — risco de perda de trabalho até isso ser resolvido.
2. Consertar o caminho OpenVINO: wrapper do text encoder, `time_ids` do SDXL, adicionar `CACHE_DIR` de kernel compilado; adicionar smoke test.
3. Compressão de peso INT8 via NNCF para o UNet no caminho OpenVINO (hoje zero código NNCF no repositório).
4. Um endpoint estilo OpenAI `/v1/images/generations` sobre a fila existente (hoje só existe `/sdapi/v1/txt2img`).
5. Decidir o destino de `backend/xpu/deep_cache.py`: reimplementar com blocos deep de baixa resolução, ou deletá-lo junto com os testes — hoje é código morto, desligado de propósito (ver ADR-008).
6. Preencher uma baseline formal de benchmark em `docs/pt-BR/BENCHMARKS.md` (B580, SD1.5 + SDXL) — a tabela está vazia hoje.
7. Pinar as versões de `openvino`, `optimum-intel` e `torch`; avaliar atualizar o `Pillow`, hoje travado em `9.5.0` (tem CVEs conhecidas).

Duas decisões seguem explicitamente em aberto (ver [docs/pt-BR/DECISIONS.md](docs/pt-BR/DECISIONS.md), seção "Decisões pendentes"): se vale a pena fazer uma ponte para o `stable-diffusion.cpp` para inferência GGUF/low-VRAM em vez de permanecer puro PyTorch, e se vale conectar o `vae_cache` ao live-preview (seu único cenário plausível de hit real) ou removê-lo.

Ver [docs/pt-BR/ROADMAP.md](docs/pt-BR/ROADMAP.md) para a versão completa deste backlog, incluindo a tabela de gap analysis da qual ele vem.

## Contribuição, segurança e conduta

- Leia o [CONTRIBUTING.md](CONTRIBUTING.md) antes de abrir um PR — ele reformula os gates do QUALITY.md para contribuidores externos (em inglês).
- Encontrou uma vulnerabilidade? Veja o [SECURITY.md](SECURITY.md) para saber como reportar de forma privada (em inglês).
- Este projeto segue o [Código de Conduta](CODE_OF_CONDUCT.md) (em inglês).

## Licença

AGPL-3.0, a mesma do Forge original — ver [LICENSE.txt](LICENSE.txt). (O arquivo se chama `LICENSE.txt` em vez de `LICENSE`; o GitHub detecta corretamente mesmo assim.)

## Créditos

- [lllyasviel](https://github.com/lllyasviel) — Stable Diffusion WebUI Forge original
- [AUTOMATIC1111](https://github.com/AUTOMATIC1111) — Stable Diffusion WebUI original
- [FellypeMelo](https://github.com/FellypeMelo) — trabalho de Intel Arc/XPU deste fork

Nota: o [CODEOWNERS](CODEOWNERS) ainda lista apenas o mantenedor do projeto original (`* @lllyasviel`), herdado do projeto pai; não foi atualizado para rotear os PRs deste fork. Ver CONTRIBUTING.md.
