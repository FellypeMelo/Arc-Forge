🇬🇧 English | [🇧🇷 Português](README.pt-BR.md)

# Arc-Forge

> Intel Arc GPU support for Stable Diffusion WebUI Forge.

[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE.txt)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](launch.py)
[![Maturity: Alpha](https://img.shields.io/badge/maturity-alpha-orange.svg)](STATE.md)
[![Upstream: Forge](https://img.shields.io/badge/upstream-stable--diffusion--webui--forge-lightgrey.svg)](https://github.com/lllyasviel/stable-diffusion-webui-forge)

Arc-Forge is a fork of [lllyasviel's Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) that adds a dedicated Intel Arc (A-series and B-series) inference path alongside the existing NVIDIA/CUDA path. Everything you already know about Forge — the Gradio UI, the `/sdapi/v1/*` REST API, LoRA, ControlNet, extensions — is unchanged. What's new lives almost entirely in `backend/xpu/`.

There is no CI pipeline and no automated release process here. This is a solo-maintained fork; treat version-to-version stability accordingly and read [STATE.md](STATE.md) before relying on it for anything unattended.

## Why this fork exists

Upstream Forge targets CUDA. Getting it to run well on Intel Arc means solving problems CUDA users never see:

- Arc's driver rejects any single allocation over 4GB ([Intel compute-runtime#627](https://github.com/intel/compute-runtime/issues/627)), which breaks naive scaled-dot-product-attention on anything but small resolutions.
- Consumer Arc cards ship with 6-16GB of VRAM, so VAE tiling and block-level weight offload aren't optional extras, they're required for SDXL to run at all on the smaller cards.
- Intel's own PyTorch extension, IPEX, has historically lagged behind upstream PyTorch releases. Arc-Forge deliberately targets native PyTorch XPU wheels instead — see ADR-002 in [docs/en/DECISIONS.md](docs/en/DECISIONS.md).

Arc-Forge packages the fixes for those problems as a GPU-detection layer plus a set of targeted workarounds, so the rest of the Forge stack (UI, API, extensions, model support) can be used unmodified.

## Architecture

```mermaid
flowchart TB
    subgraph Startup
        A["webui-user.bat / webui.sh"] --> B["launch.py"]
        B --> C["webui.py<br/>sets SYCL_CACHE_PERSISTENT, ONEDNN_* env vars<br/>before torch is imported"]
    end
    C --> D["modules_forge.initialize_forge"]
    D --> E["modules/<br/>Gradio UI + FastAPI /sdapi/v1/* API"]
    E --> F["backend/<br/>loader.py, diffusion_engine/ (sd15, sdxl, sd35, flux, chroma, z_image),<br/>patcher/ (lora, controlnet, vae, unet), sampling/"]
    F --> G["backend/xpu/<br/>device.py (GPU detection) · config.py (per-GPU VRAM/VAE profile)<br/>attention.py (chunked SDPA, 4GB-safe) · block_manager.py (JIT weight offload)<br/>vae_cache.py (wired, off by default) · memory.py · safety.py · stats.py"]
    F -. "optional, off by default" .-> H["backend/openvino.py<br/>optimum-intel path — broken end-to-end, see ADR-009"]
    F --> I["extensions-builtin/<br/>ControlNet, LoRA, MultiDiffusion, Never-OOM,<br/>preprocessors (detectron2, midas, ...)"]
```

`backend/xpu/` and the OpenVINO path are the fork's own contribution. Everything else in the diagram is inherited from upstream Forge.

## Quickstart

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

The first launch creates a virtual environment, installs dependencies, and starts the Gradio UI on `http://127.0.0.1:7860`. `webui-user.bat` already sets `COMMANDLINE_ARGS=--skip-torch-cuda-test --pin-shared-memory --cuda-stream`, which is what a CUDA-less XPU box needs to boot. `webui-user.sh` ships with `COMMANDLINE_ARGS` commented out (the unmodified upstream template) — on Linux, uncomment it and set the same flags yourself.

At runtime, `backend/xpu/device.py` reads the XPU device name, matches it against known Arc model strings, and `backend/xpu/config.py` applies that GPU's VRAM mode and VAE-tiling defaults automatically — there is no manual GPU-selection step.

### Choosing a PyTorch build

```powershell
.\install-pytorch-xpu.bat
```

Installs into the existing `venv`/`.venv` and lets you pick:

| Option | What it installs |
|---|---|
| **Stable** | `torch`/`torchvision`/`torchaudio` from the `xpu` PyTorch wheel index |
| **Nightly** | Same, from the `nightly/xpu` index (`--pre`) |

### Out of memory?

Add `--always-low-vram` (or `--always-no-vram --vae-in-cpu` for extreme cases) to `COMMANDLINE_ARGS` in `webui-user.bat`/`webui-user.sh`, or enable **Never OOM Integrated -> Enabled for VAE (always tiled)** in the UI.

## Supported GPUs

**Only the Arc B580 has been run and validated on real hardware** — per [STATE.md](STATE.md): "gera imagem em Arc B580 real (SD1.5 validado)". Every other GPU below ships with a config profile in `backend/xpu/config.py` (VRAM mode + VAE tiling picked automatically by detected model) but has **not** been confirmed to actually generate an image on that hardware; STATE.md explicitly flags the A750 8GB as "não testado" (untested), and the rest are in the same position.

| GPU | VRAM | Hardware validation | Auto-applied config |
|---|---|---|---|
| **Arc B580** | 12GB | **Validated** — real hardware, SD1.5, tests green | `vram_mode=normal`, VAE tiling forced on |
| Arc B570 | 10GB | Not tested on real hardware | `vram_mode=normal`, VAE tiling on |
| Arc A770 | 16GB | Not tested on real hardware | `vram_mode=normal`, VAE tiling off |
| Arc A750 | 8GB | Not tested on real hardware (STATE.md: "não testado") | `vram_mode=low`, VAE tiling on |
| Arc A580 | 8GB | Not tested on real hardware | `vram_mode=low`, VAE tiling on |
| Arc A380 | 6GB | Not tested on real hardware | `vram_mode=low`, VAE tiling on |
| Arc A310 | 4GB | Not tested on real hardware | `vram_mode=no_vram`, VAE tiling on |

"Not tested" means the configuration profile exists and is reasoned about (VRAM headroom, tiling need) but has no recorded run on that GPU — it is an informed default, not a measurement. NVIDIA/CUDA GPUs continue to work through the unmodified upstream path.

## OpenVINO: experimental and currently broken

An optional inference path via `optimum-intel`/OpenVINO exists (`backend/openvino.py`, flag `openvino_enable`, off by default). **As of the last recorded state, it does not work end-to-end.** Per [docs/en/DECISIONS.md, ADR-009](docs/en/DECISIONS.md) and STATE.md:

- The text-encoder wrapper only implements `forward()`, but the engine accesses `text_encoder.transformer.text_model.embeddings` directly — this raises an `AttributeError` before generation can start.
- The SDXL path passes an incorrect tensor for `time_ids` (a 1536-dim embedding where a raw `[B, 6]` tensor is expected).
- LoRA and ControlNet are no-ops on this path; `control` inputs are silently ignored.
- There is no compiled-kernel cache (`CACHE_DIR`), so every load re-JITs.
- Zero test coverage exists for `backend/openvino.py`.

Do not enable `openvino_enable` expecting a working generation today. The PyTorch XPU path (default) is the one that has been run successfully.

## Verified results

The only performance number in this repository is a single, informal, unreproduced measurement, recorded in [docs/en/BENCHMARKS.md](docs/en/BENCHMARKS.md) and referenced in ADR-004:

> Arc B580, SD1.5, 512x512, 20 steps, warm generation: 6.84s -> 3.95s with `channels_last` (NHWC) layout — a 1.73x speedup. Measured once on real hardware; **not reproduced since**, and the formal results table in docs/en/BENCHMARKS.md (GPU / driver / model / resolution / it/s / peak VRAM / commit) has zero filled rows.

Treat this as "channels_last helped once, on one card, in one scenario" rather than a general performance claim. `channels_last` is on by default for the paths it has been exercised on; see ADR-004 for the toggle if you need to rule it out while debugging.

## Testing & CI

There is **no CI pipeline in this repository** — upstream Forge deleted its entire `.github/` directory (workflows, issue templates, PR template) in 2024, and this fork has not restored automated checks yet. Anything below is verified by running it locally, not by a bot.

```bash
# Python unit tests (mock-based, no GPU required)
python -m pytest tests/ -x -q

# JS lint (UI code)
npm run lint
```

`tests/` currently has 19 files: `conftest.py`, 4 tests for pre-existing upstream utility functions (`test_util.py`, `test_safe.py`, `test_sanitize_filename.py`, `test_backend_utils.py`), and 14 tests added together in the fork's `wip` snapshot commit, covering the XPU layer and inference hot paths (`test_xpu_config.py`, `test_xpu_device.py`, `test_xpu_block_manager.py`, `test_xpu_deep_cache.py`, `test_xpu_architecture.py`, `test_xpu_stats.py`, `test_xpu_vae_cache.py`, `test_attention_oom_fallback.py`, `test_compute_cond_mark_cache.py`, `test_condition_concat.py`, `test_hotpath_tensor_ops.py`, `test_image_saver_async.py`, `test_memory_management_dtype.py`, `test_unet_timestep_embedding.py`). All of them run against mocks — **none require a physical Arc GPU, and none generate an actual image.** There are no integration tests and no image-generation tests anywhere in the repo. [docs/en/ARCHITECTURE.md](docs/en/ARCHITECTURE.md) states this directly ("No integration/real-generation tests"). Real-hardware validation is manual and recorded in STATE.md and docs/en/BENCHMARKS.md, not enforced by any automated gate.

[QUALITY.md](QUALITY.md) (pt-BR, root) defines the gates a change is expected to pass (tests green, <5% perf regression vs. the last BENCHMARKS.md entry, no new warnings, docs updated in the same changeset, STATE.md kept current, functional on 8GB VRAM) — today these are self-checked, not machine-enforced. See [docs/en/TESTING.md](docs/en/TESTING.md) for the same gates restated in English with run instructions.

## Project layout

```
Arc-Forge/
├── webui.py, launch.py          # entry points; env vars set before torch import
├── modules/, modules_forge/     # Gradio UI, /sdapi/v1/* API, request pipeline (upstream)
├── backend/
│   ├── loader.py, diffusion_engine/, patcher/, sampling/   # inference engine (upstream)
│   ├── xpu/                     # Arc-Forge's own code: device detection, per-GPU
│   │                             config, chunked attention, block offload, VAE cache
│   └── openvino.py              # optional OpenVINO path (off by default, broken)
├── extensions-builtin/          # vendored upstream extensions (ControlNet, LoRA, ...)
├── packages_3rdparty/           # vendored third-party packages (e.g. gguf)
├── tests/                       # pytest suite (19 files, mock-based)
├── docs/                        # bilingual internal docs: docs/en/, docs/pt-BR/ (see docs/README.md)
├── STATE.md                     # current status, backlog, blockers (pt-BR, dated log)
└── QUALITY.md                   # quality gates for every change (pt-BR)
```

## Project docs

Arc-Forge's internal engineering docs live in [docs/](docs/README.md), mirrored in English and pt-BR with the same filenames and structure in both trees — start at [docs/README.md](docs/README.md) for the full index.

| Doc | Content |
|---|---|
| [docs/en/ARCHITECTURE.md](docs/en/ARCHITECTURE.md) | Components and data flow |
| [docs/en/DECISIONS.md](docs/en/DECISIONS.md) | ADRs — why native XPU and not IPEX, why OpenVINO is off by default, etc. |
| [docs/en/API.md](docs/en/API.md) | CLI flags + REST API (`/sdapi/v1/*`) reference |
| [docs/en/BENCHMARKS.md](docs/en/BENCHMARKS.md) | Benchmark methodology and results log |
| [docs/en/ROADMAP.md](docs/en/ROADMAP.md) | Gap analysis, known issues, prioritized backlog (derived from STATE.md) |
| [docs/en/TESTING.md](docs/en/TESTING.md) | Quality gates and how to run them locally (derived from QUALITY.md) |

Two documents stay at the repository root, in pt-BR only, as the project's live working notes (not mirrored — the docs above are periodic restatements of them, not replacements):

| Doc | Content |
|---|---|
| [STATE.md](STATE.md) | Current state, prioritized backlog, blockers — dated session log (pt-BR) |
| [QUALITY.md](QUALITY.md) | Quality gates for every change (pt-BR) |
| [XPU_JOURNAL.md](XPU_JOURNAL.md) | Dated engineering-learning entries (English) |

## Roadmap

Sourced from STATE.md's own backlog, in the order it lists them:

1. Commit the 27 files of uncommitted WIP that predate this snapshot (deletions of the old `modules/intel/*`/`modules/xpu_specific.py` integration in favor of `backend/xpu/`) — work-loss risk until this lands.
2. Fix the OpenVINO path: text-encoder wrapper, SDXL `time_ids`, add a compiled-kernel `CACHE_DIR`; add a smoke test.
3. NNCF INT8 weight compression for the UNet on the OpenVINO path (currently zero NNCF code in the repo).
4. An OpenAI-style `/v1/images/generations` endpoint over the existing queue (today only `/sdapi/v1/txt2img` exists).
5. Decide the fate of `backend/xpu/deep_cache.py`: reimplement with deep low-resolution blocks, or delete it and its tests — it is currently dead code, deliberately disabled (see ADR-008).
6. Fill in a formal benchmark baseline in `docs/en/BENCHMARKS.md` (B580, SD1.5 + SDXL) — the table is currently empty.
7. Pin `openvino`, `optimum-intel`, and `torch` versions; evaluate bumping `Pillow` off of the current `9.5.0` (has known CVEs).

Two decisions are explicitly still open (see [docs/en/DECISIONS.md](docs/en/DECISIONS.md), "Pending decisions"): whether to bridge to `stable-diffusion.cpp` for GGUF/low-VRAM inference instead of staying pure-PyTorch, and whether to wire `vae_cache` into live-preview (its one plausible real-hit scenario) or remove it.

See [docs/en/ROADMAP.md](docs/en/ROADMAP.md) for the fuller version of this backlog, including the gap-analysis table it is sourced from.

## Contributing, security, and conduct

- Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR — it restates QUALITY.md's gates for outside contributors.
- Found a vulnerability? See [SECURITY.md](SECURITY.md) for how to report it privately.
- This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

AGPL-3.0, same as upstream Forge — see [LICENSE.txt](LICENSE.txt). (The file is named `LICENSE.txt` rather than `LICENSE`; GitHub still detects it correctly.)

## Credits

- [lllyasviel](https://github.com/lllyasviel) — original Stable Diffusion WebUI Forge
- [AUTOMATIC1111](https://github.com/AUTOMATIC1111) — original Stable Diffusion WebUI
- [FellypeMelo](https://github.com/FellypeMelo) — Arc-Forge's Intel Arc/XPU work (this fork)

Note: [CODEOWNERS](CODEOWNERS) currently still lists only the upstream maintainer (`* @lllyasviel`) inherited from the parent project; it has not been updated to route this fork's own PRs. See CONTRIBUTING.md.
