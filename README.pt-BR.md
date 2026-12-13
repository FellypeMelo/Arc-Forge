<div align="center">

<img src="rust-ui/web/logo.svg" width="76" height="76" alt="Logo do Arc-Forge" />

# Arc-Forge

**Estúdio de Difusão de IA Independente para Intel Arc XPU & Motor MCP Nativo em Rust**

[English](README.md) | Português (Brasil)

[![Tests](https://github.com/FellypeMelo/Arc-Forge/actions/workflows/tests.yml/badge.svg)](.github/workflows/tests.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%203.0-blue.svg)](LICENSE.txt)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rust Stable](https://img.shields.io/badge/Rust-stable-000000?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Target: Intel Arc XPU](https://img.shields.io/badge/Target-Intel%20Arc%20XPU-0071C5?logo=intel&logoColor=white)](https://pytorch.org/)
[![MCP Native](https://img.shields.io/badge/MCP-42%20Tools%20%7C%20HTTP%20%26%20Stdio-7C3AED)](docs/MCP.md)

</div>

---

## Visão Geral

**Arc-Forge v2.2** é um estúdio independente de geração de imagens por IA projetado do zero para **Intel Arc XPU** e **controle total por agentes de IA**. Um único binário Rust/Axum (`rust-ui/`) serve a interface web Liquid Glass embutida, gerencia uma fila assíncrona FIFO unificada, expõe um motor nativo **Model Context Protocol (MCP)** com **42 tools** e supervisiona o worker PyTorch XPU headless (`server.py` + `backend/`).

## Principais Recursos

- **Motor PyTorch XPU Puro para Intel Arc (Zero CUDA):** Execução 100% nativa em PyTorch XPU (`bfloat16`/`fp16`), convoluções `channels_last` (NHWC), atenção SDPA fundida `<4 GB`, offload de blocos em CPU pinada (`backend/xpu/block_manager.py`), isolamento estrito de estágios (`StageIsolator`), Tiled VAE 1-pass com feathering e carregamento rápido via `mmap`.
- **Motor MCP Nativo em Rust (`rust-ui/src/mcp.rs`):** Embutido no binário `arc-forge-ui` com **Streamable HTTP (`POST /mcp`)** e **`--mcp-stdio`** (standalone ou ponte via `--mcp-gateway-url`). Expõe **42 tools**, **8 resources**, **3 resource templates** e **3 prompts** — permitindo que agentes de IA consultem VRAM, planejem execução, busquem e baixem modelos, gerem imagens, criem máscaras de inpaint, comparem variações, façam upscale e gerenciem presets.
- **Fila Assíncrona FIFO Compartilhada + Sync ao Vivo na UI (`rust-ui/src/jobs.rs`):** Web UI, API REST e agentes MCP compartilham a mesma fila serializada na GPU, com histórico em `outputs/.cache/jobs_history.jsonl` e SSE em tempo real (`/api/v1/jobs/events`). Quando um agente MCP gera uma imagem, o Studio atualiza ao vivo.
- **Estúdio Liquid Glass Unificado (`rust-ui/web/`):** Interface única com **Studio**, **Styles (LoRAs)**, **Gallery**, **Navegador Civitai**, **Presets**, canvas de inpainting **Erase & Redraw**, **MOSS Layout Boxes**, **Hires.fix em 2 Passos** e **Upscaler Neural Spandrel** (`2×`/`4×`).
- **Integração Civitai & HuggingFace Hub (`civitai.rs`, `hf.rs`):**
  - **Civitai (`civitai.com` e `civitai.red`):** Busca enxuta otimizada para IA com trigger words (`trained_words`) e `sha256`, filtro `base_models` (`Flux.1 D`, `SDXL 1.0`, `Pony`, `Illustrious`, `SD 1.5`), leitura automática de `CIVITAI_API_KEY`, retomada HTTP `Range`, proteção contra sobrescrita (`409 Conflict`) e cancelamento.
  - **HuggingFace Hub:** Busca de repositórios, listagem recursiva de arquivos de modelo, leitura automática de `HF_TOKEN`, retomada HTTP `Range`, proteção contra sobrescrita e cancelamento.
- **Ferramentas Autônomas de Visão e Edição:** `create_mask` em Rust puro (máscaras com feathering e inversão em `outputs/.masks/`), `compare_images` (grade de 2–9 imagens) e `save_reference_image` (`outputs/.refs/`), sem tráfego de megabytes em base64.
- **Presets Salvos e Segurança `--api-token`:** 4 presets built-in + presets do usuário persistidos em `outputs/.presets.json`, e autenticação opcional em tempo constante (`--api-token` ou `ARC_FORGE_API_TOKEN`) via Bearer / `X-API-Key` / `?token=` protegendo `/api/*`, `/v1/*`, `/gallery/api/*` e `/mcp`.

---

## Arquitetura

```mermaid
flowchart LR
    UI["Studio no Navegador (http://127.0.0.1:7860)"] <-->|"HTTP / SSE"| GW
    Agent["Agente de IA (MCP HTTP / --mcp-stdio)"] <-->|"JSON-RPC 2.0"| GW

    subgraph GW["Gateway Rust & Motor MCP (rust-ui/)"]
        Assets["UI Liquid Glass Embutida"]
        MCP["Motor MCP Nativo (42 Tools, Resources, Prompts)"]
        Jobs["Fila FIFO Assíncrona + SSE (/api/v1/jobs/*)"]
        Gal["Galeria & Metadados PNG (/gallery/*)"]
        Hubs["Downloaders Civitai & HuggingFace Hub"]
        Presets["Presets Salvos & Middleware de Auth"]
        Sup["WorkerSupervisor"]
    end

    GW <-->|"HTTP / SSE (127.0.0.1:7861)"| Py["server.py (Worker FastAPI XPU Headless)"]

    subgraph PyBox["Motor Python XPU (backend/)"]
        Py --> Reg["models_registry.py + recipes.toml"]
        Py --> Eng["diffusion_engine/ (SD1.5, SDXL, Flux, Chroma, SD3.5, Z-Image, MOSS)"]
        Py --> XPU["xpu/ (Block Offload, Fused SDPA, VRAM Planner, Tiled Diffusion, Spandrel)"]
    end
```

---

## Início Rápido

### Pré-requisitos

- **GPU:** Intel Arc dedicada (séries A ou B) ou gráficos integrados Intel Core Ultra Arc.
- **Drivers:** Drivers Intel GPU atualizados para Linux ou Windows.
- **Python:** 3.10+ (`venv` recomendado).
- **Rust:** Toolchain stable (`cargo`) para compilar o `rust-ui` na primeira execução.

### 1. Clonar e Criar o Ambiente Virtual

```bash
git clone https://github.com/FellypeMelo/Arc-Forge.git
cd Arc-Forge
python3 -m venv venv
```

Ative o ambiente virtual:

- **Linux:** `source venv/bin/activate`
- **Windows (cmd):** `venv\Scripts\activate.bat`

### 2. Instalar o PyTorch XPU e as Dependências

- **Windows:**
  ```bat
  .\install-pytorch-xpu.bat
  pip install -r requirements_versions.txt
  ```
- **Linux:**
  ```bash
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
  pip install -r requirements_versions.txt
  ```

Verifique se o PyTorch reconhece a GPU Intel Arc:

```bash
python -c "import torch; print(torch.__version__, torch.xpu.is_available())"
```

### 3. Adicionar Modelos e Iniciar o Arc-Forge

Coloque checkpoints em `models/Stable-diffusion/`, LoRAs em `models/Lora/` e upscalers em `models/ESRGAN/` — ou abra o Arc-Forge primeiro e baixe pela aba **Civitai** ou via **MCP** (`civitai_download` / `hf_download`).

- **Linux:** `./arc-forge.sh`
- **Windows:** `.\arc-forge.bat`

Abra **`http://127.0.0.1:7860`** no navegador.

### Modo Pré-visualização Somente UI (Sem GPU / Sem Worker Python)

Explore o Studio, Galeria, Presets, Civitai e o servidor `/mcp` sem GPU:

```bash
./arc-forge.sh --no-spawn
```

---

## Controle por Agente de IA via MCP

Conecte qualquer cliente MCP (Antigravity, Claude Desktop, Cursor, etc.) — consulte [`docs/MCP.md`](docs/MCP.md) para a referência completa.

### Streamable HTTP (Recomendado com o Studio Rodando)

```json
{
  "mcpServers": {
    "arc-forge": {
      "url": "http://127.0.0.1:7860/mcp"
    }
  }
}
```

### Ponte Stdio (Anexada ao Gateway em Execução)

```json
{
  "mcpServers": {
    "arc-forge": {
      "command": "/caminho/para/Arc-Forge/rust-ui/target/release/arc-forge-ui",
      "args": ["--mcp-stdio", "--mcp-gateway-url", "http://127.0.0.1:7860"]
    }
  }
}
```

### Variáveis de Ambiente e Segurança

| Variável | Finalidade |
|---|---|
| `CIVITAI_API_KEY` | Usada automaticamente nas buscas, detalhes e downloads do Civitai quando omitida |
| `HF_TOKEN` | Usada automaticamente nas buscas, listagem e downloads do HuggingFace Hub quando omitida |
| `ARC_FORGE_API_TOKEN` | Ativa proteção Bearer / `X-API-Key` / `?token=` em `/api/*`, `/v1/*`, `/gallery/api/*` e `/mcp` (ou `--api-token`) |

---

## Modelos Suportados e Estrutura de Pastas

Receitas de modelos e detecção automática ficam em [`models/recipes.toml`](models/recipes.toml) e [`backend/models_registry.py`](backend/models_registry.py):

| Arquitetura | Pasta | Observações |
|---|---|---|
| **SD 1.5** | `models/Stable-diffusion/` | Checkpoints padrão e pesos single-file |
| **SDXL / Turbo / Lightning** | `models/Stable-diffusion/` | Detecção automática de modelos destilados (4–8 passos vs 25) |
| **FLUX.1-dev / FLUX.1-schnell** | `models/Stable-diffusion/` + `models/shared/` | Receitas padrão e Schnell, suporte a GGUF |
| **Chroma** | `models/Stable-diffusion/` + `models/shared/` | Arquitetura DiT com encoders compartilhados |
| **SD 3 / SD 3.5** | `models/Stable-diffusion/` + `models/shared/` | Checkpoints Medium / Large |
| **Z-Image / Z-Image Turbo** | `models/Stable-diffusion/` + `models/shared/` | Receitas destiladas e base |
| **MOSS-Image** | `models/Stable-diffusion/` + `models/shared/` | DiT 5B + Qwen3.5-9B + FLUX.2 VAE + caixas regionais |
| **Generic Diffusers** | `models/Stable-diffusion/` | Pastas de pipeline HuggingFace Diffusers |

```text
models/
├── Stable-diffusion/   # Checkpoints, DiTs single-file, GGUF, pastas Diffusers
├── Lora/               # Pesos LoRA, LoCon, DoRA
├── ESRGAN/             # Upscalers neurais (ESRGAN, SwinIR, etc.)
├── VAE/                # Pesos VAE avulsos
├── unet/               # Pesos UNet / DiT avulsos (downloads HF)
├── clip/               # Text encoders avulsos (downloads HF)
├── shared/             # Encoders e VAEs compartilhados (T5-XXL, CLIP-L, Qwen3-4B, Qwen3.5-9B, FLUX VAE)
└── recipes.toml        # Perfis de arquitetura e receitas padrão de sampler/passos
```

---

## Suporte a Hardware Intel Arc

| GPU | VRAM | Perfil de Execução |
|---|---|---|
| **Arc B580** | 12 GB | Modo residente rápido; offload de blocos em CPU pinada para DiTs grandes |
| **Arc B570** | 10 GB | Modo balanceado residente / offload de blocos |
| **Arc A770** | 16 GB / 8 GB | 16 GB residente na maioria dos pipelines; 8 GB usa offload dinâmico |
| **Arc A750 / A580** | 8 GB | Offload dinâmico em CPU pinada + guarda SDPA chunked `<4 GB` |
| **Arc A380** | 6 GB | Offload agressivo de blocos + VAE/difusão em blocos para pouca VRAM |
| **Core Ultra (iGPU)** | Compartilhada | Fallback de memória unificada (`XPU`) |

> [!NOTE]
> **Honestidade na Validação:** Apenas a **Intel Arc B580 (12 GB)** possui benchmarks físicos registrados anteriormente (SD 1.5 NHWC / SDXL). A validação E2E em GPU física da arquitetura v2.2 (Gateway Rust + Motor MCP + Worker Python XPU) em Flux, SD 3.5, Z-Image, MOSS-Image e demais modelos Arc segue pendente.

---

## Visão Geral da API e Testes

### Principais Endpoints

| Endpoint | Finalidade |
|---|---|
| `POST /mcp` | Endpoint MCP JSON-RPC 2.0 Streamable HTTP (42 tools, resources, prompts) |
| `POST /api/v1/jobs`, `GET /api/v1/jobs`, `GET /api/v1/jobs/events` | Fila FIFO unificada e stream SSE ao vivo |
| `GET /api/v1/presets`, `POST /api/v1/presets`, `DELETE /api/v1/presets/{name}` | Presets built-in e salvos |
| `POST /api/v1/generate`, `POST /api/v1/upscale`, `POST /api/v1/interrupt` | Geração direta, upscale Spandrel/Lanczos e interrupção segura |
| `POST /api/v1/models/load`, `POST /api/v1/models/unload`, `GET /api/v1/models/downloads` | Ciclo de vida do modelo e rastreio de downloads Python |
| `POST /v1/images/generations` | Endpoint compatível com a OpenAI Images API |
| `GET /api/v1/civitai/*`, `POST /api/v1/civitai/*` | Busca, detalhes, download retomável e cancelamento no Civitai |
| `GET /api/v1/hf/*`, `POST /api/v1/hf/*` | Busca, listagem, download retomável e cancelamento no HuggingFace Hub |
| `GET /gallery/api/images`, `/gallery/thumbs/{path}`, `/gallery/files/{path}` | Galeria com cache de metadados PNG e thumbnails |

### Testes Locais e CI

A CI automatizada ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) executa testes Python, testes Rust, checagem de sintaxe JS e `pip-audit` a cada push e PR:

```bash
python -m pytest tests/ -m "not e2e" -q
cd rust-ui && cargo test && cargo build --release
node --check rust-ui/web/app.js
```

---

## Documentação, Contribuição e Segurança

- [Referência do Motor MCP](docs/MCP.md)
- [Índice da Documentação](docs/README.md)
- [Estado do Projeto](STATE.md)
- [Padrões de Qualidade](QUALITY.md)
- [Guia de Contribuição](CONTRIBUTING.md)
- [Política de Segurança](SECURITY.md)
- [Changelog](CHANGELOG.md)

## Licença e Stack Tecnológica

O Arc-Forge é licenciado sob a **GNU Affero General Public License v3.0** — veja [`LICENSE.txt`](LICENSE.txt).

Construído com **Intel PyTorch XPU**, **Rust (Axum / Tokio)**, **Model Context Protocol (MCP)**, **HuggingFace Diffusers** e **Spandrel**.
