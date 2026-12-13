# Contributing to Arc-Forge

Arc-Forge is an independent **Intel Arc XPU AI Diffusion Studio & MCP Engine** combining a native PyTorch XPU Python worker (`server.py` + `backend/`) with a Rust/Axum Web Gateway & MCP server (`rust-ui/`).

Automated CI ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs Python tests, Rust gateway/MCP tests, Web UI syntax checks, and `pip-audit` on every push and pull request. Please run the local checks below before opening a PR.

## Before you start

- Read [STATE.md](STATE.md) for current status, backlog, and hardware validation notes.
- Read [docs/en/DECISIONS.md](docs/en/DECISIONS.md) for the ADRs behind architectural choices (native PyTorch XPU vs IPEX, `<4 GB` chunked SDPA, `channels_last` NHWC, Rust Web Gateway + Native MCP Engine, unified FIFO job queue).
- Changes touching `backend/xpu/`, `backend/attention.py`, `backend/memory_management.py`, or `backend/openvino.py` should include a benchmark check against [docs/en/BENCHMARKS.md](docs/en/BENCHMARKS.md) and, when possible, a smoke test on real Intel Arc hardware.

## Development setup

```bash
git clone https://github.com/FellypeMelo/Arc-Forge.git
cd Arc-Forge
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate.bat
pip install -r requirements_versions.txt
./arc-forge.sh             # Windows: .\arc-forge.bat
```

See [README.md](README.md#quickstart) for PyTorch XPU installation (`install-pytorch-xpu.bat` on Windows or `--index-url https://download.pytorch.org/whl/xpu` on Linux) and UI-only preview mode (`--no-spawn`).

## Quality gates

[QUALITY.md](QUALITY.md) is the source of truth; summary for contributors:

1. **Tests pass.** `python -m pytest tests/ -m "not e2e" -q` and `cd rust-ui && cargo test` pass with zero failures and no leaked filesystem artifacts.
2. **Web UI syntax passes.** `node --check rust-ui/web/app.js` exits cleanly when JS is modified.
3. **No unjustified performance regression.** Benchmarked XPU paths stay within 5% of [docs/en/BENCHMARKS.md](docs/en/BENCHMARKS.md) or document the rationale in [docs/en/DECISIONS.md](docs/en/DECISIONS.md).
4. **No new warnings.** Startup and generation introduce no new warnings or tracebacks.
5. **Docs updated in the same changeset.** Changes to behavior, HTTP/MCP APIs, or architecture update `docs/en/*`, `docs/pt-BR/*`, `docs/MCP.md`, and `STATE.md` in the same PR.
6. **Functional on 8GB VRAM.** Minimum supported GPU tier is Arc A750/A580 (8GB); SDXL 1024×1024 must complete without OOM via stage isolation and tiled VAE.

Run locally before opening a PR:

```bash
python -m pytest tests/ -m "not e2e" -q
cd rust-ui && cargo test && cargo build --release
node --check rust-ui/web/app.js
```

## Pull requests

- Keep PRs scoped to one logical change.
- Fill in the PR template checklist honestly — mark hardware-dependent gates clearly if you only ran mock tests.
- Keep hardware validation claims accurate (distinguish real Intel Arc GPU runs from mock/code-level checks).

## Reporting bugs, features, and security issues

- Use the issue templates under `.github/ISSUE_TEMPLATE/` and include your Intel Arc GPU model, driver version, and VRAM profile.
- **Do not** open a public issue for a security vulnerability — see [SECURITY.md](SECURITY.md).
