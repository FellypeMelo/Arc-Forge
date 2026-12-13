🇬🇧 English | [🇧🇷 Português](../pt-BR/TESTING.md)

# TESTING & QUALITY GATES — Arc-Forge

Derived from [QUALITY.md](../../QUALITY.md). Automated CI runs via [`.github/workflows/tests.yml`](../../.github/workflows/tests.yml) on every push and pull request to `main`.

## Gates

1. **Tests green.** `python -m pytest tests/ -m "not e2e" -q` and `cd rust-ui && cargo test` pass with zero failures and no leaked artifacts (e.g., stray `MagicMock/` directories).
2. **Web UI JS syntax clean.** `node --check rust-ui/web/app.js` exits `0`.
3. **No benchmark regression >5%.** Compare it/s and peak VRAM against the matching row in [BENCHMARKS.md](BENCHMARKS.md) (same GPU + model + resolution + steps). Any regression >5% must be reverted or justified in [DECISIONS.md](DECISIONS.md).
4. **Zero new warnings.** Clean startup and generation produce no new warnings or tracebacks.
5. **Docs updated.** Changes to behavior, HTTP/MCP APIs, or architecture update `README*`, `docs/en/*`, `docs/pt-BR/*`, `docs/MCP.md`, and `STATE.md` in the same PR.
6. **Functional on 8GB VRAM.** Minimum supported GPU tier: Arc A750/A580 (8GB). SDXL 1024×1024 must complete without OOM via stage isolation and tiled VAE.

## Quick Verification

```bash
# 1. Python non-e2e tests (runs without physical GPU)
python -m pytest tests/ -m "not e2e" -q

# 2. Rust Web Gateway & MCP Engine tests + release build
cd rust-ui && cargo test && cargo build --release

# 3. Web UI JS syntax check
node --check rust-ui/web/app.js
```

## Golden Rule

Changes to `backend/xpu/`, `backend/attention.py`, `backend/memory_management.py`, or `backend/openvino.py` require a benchmark check (Gate 3) plus a smoke test on real Intel Arc hardware before claiming GPU validation. Mocks verify host logic, not silicon throughput.
