# Contributing to Arc-Forge

Arc-Forge is a fork of [Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) focused on Intel Arc (XPU) support. This document covers the fork's own contribution norms. It does not attempt to restate upstream Forge's general conventions for the parts of the codebase (`modules/`, `extensions-builtin/`, etc.) that are inherited unmodified.

There is currently no CI in this repository (see [README.md](README.md#testing--ci)), so everything below is checked by the reviewer and the contributor by hand, not by a bot. Please run the checks yourself before opening a PR.

## Before you start

- Read [STATE.md](STATE.md) for the current backlog and known blockers — it's possible what you want to work on is already understood and prioritized (or already known-broken with a documented reason).
- Read [docs/en/DECISIONS.md](docs/en/DECISIONS.md) for the ADRs behind non-obvious choices (why native PyTorch XPU and not IPEX, why OpenVINO is off by default, why `channels_last` defaults on, etc.) so you don't re-litigate a decision that was made deliberately.
- If your change touches `backend/xpu/`, `backend/attention.py`, `backend/memory_management.py`, or `backend/openvino.py`, expect it to require a benchmark run and, ideally, a smoke test on real Arc hardware — mocks alone don't prove performance or correctness for these paths.

## Development setup

```bash
git clone https://github.com/FellypeMelo/Arc-Forge
cd Arc-Forge
# Windows
.\webui-user.bat
# Linux
./webui.sh
```

The first launch creates a virtual environment and installs dependencies. See [README.md](README.md#quickstart) for GPU-specific flags.

## Quality gates

[QUALITY.md](QUALITY.md) is the source of truth; this is a summary for contributors:

1. **Tests pass.** `python -m pytest tests/ -x -q` with no failures. XPU tests are mock-based and run without a physical GPU. Don't leave test artifacts behind (e.g., a stray `MagicMock/` directory at repo root means a mock wasn't configured correctly — fix the test).
2. **No unjustified performance regression.** If you touch a benchmarked path, compare it/s and peak VRAM against the last matching row in [docs/en/BENCHMARKS.md](docs/en/BENCHMARKS.md) (same GPU, model, resolution, steps). A regression over 5% needs to be reverted or explicitly justified in [docs/en/DECISIONS.md](docs/en/DECISIONS.md).
3. **No new warnings.** A clean startup log and one generation should not introduce new warnings or tracebacks versus the current baseline. Pre-existing warnings should be documented, not expanded.
4. **Docs updated in the same changeset.** If you change behavior, an interface, or the architecture, update `docs/en/ARCHITECTURE.md` + `docs/pt-BR/ARCHITECTURE.md`, `docs/en/API.md` + `docs/pt-BR/API.md`, or `docs/en/DECISIONS.md` + `docs/pt-BR/DECISIONS.md` in the same PR — not as a follow-up.
5. **STATE.md kept current.** If your change affects what STATE.md describes as working, broken, or blocked, update it.
6. **Functional on 8GB VRAM.** The minimum supported scenario is an Arc A750/A580-class GPU (8GB). SDXL at 1024x1024 with tiled VAE must complete without OOM in low-VRAM mode. A feature that only works with 12GB+ needs an explicit fallback or gate.

Run locally before opening a PR:

```bash
python -m pytest tests/ -q   # Python tests
npm run lint                  # JS lint (UI code)
```

## Pull requests

- Keep PRs scoped to one change. The `backend/xpu/` layer is small and easy to review in isolation; large mixed diffs are hard to bisect when something regresses on real hardware later.
- Fill in the PR template checklist honestly — if a gate doesn't apply (e.g., no benchmarked path touched), say so rather than leaving it unchecked with no explanation.
- Claims of "works on Arc `<model>`" should say whether that's from real hardware or from reading the code/config. STATE.md and README.md currently distinguish "validated on real hardware" (only the B580, as of this writing) from "config present, untested" for every other Arc model — please keep that distinction accurate rather than upgrading a config profile to a validated claim without a real run.

## Scope note on upstream code

Files vendored from upstream Forge or third-party projects (`extensions-builtin/**`, `packages_3rdparty/**`, `backend/README.md`, and root files like `CHANGELOG.md`, `NEWS.md`, `CITATION.cff`, `LICENSE.txt`) are not owned by this fork. If you find a bug there that also exists upstream, consider reporting it to the upstream project as well; changes here should stay minimal and clearly flagged as fork-specific patches, not silent reformatting.

## Reporting bugs and requesting features

Use the issue templates under `.github/ISSUE_TEMPLATE/`. For Arc/XPU bug reports, include your GPU model, driver version, and whether `--always-low-vram`/tiled VAE was active — the config in `backend/xpu/config.py` behaves differently per GPU and per VRAM mode, and that context is usually the first thing needed to reproduce.

## Reporting security issues

Do not open a public issue for a security vulnerability. See [SECURITY.md](SECURITY.md).
