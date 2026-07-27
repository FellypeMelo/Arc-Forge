🇬🇧 English | [🇧🇷 Português](../pt-BR/TESTING.md)

# TESTING & QUALITY GATES — Arc-Forge

This document is derived from [QUALITY.md](../../QUALITY.md), the project's own quality-gate checklist (pt-BR, kept at the repository root). QUALITY.md is the authoritative version; this is its English restatement, expanded with concrete run instructions.

No merge/delivery skips gates. There is no silent exception — an exception is valid only if it is documented in [ROADMAP.md](ROADMAP.md) (the English mirror of STATE.md).

**Important honesty note:** none of the gates below are machine-enforced. There is no CI pipeline anywhere in this repository — upstream Forge deleted its entire `.github/` directory (workflows, issue templates, PR template) in 2024, and this fork has not restored it. Every gate is currently self-checked by whoever makes the change, manually, before merging.

## Gates

1. **Tests green.** `python -m pytest tests/ -x -q` with no failures. The XPU tests use mocks — they run without a GPU. Do not leave artifacts behind (e.g. a `MagicMock/` directory at the repo root means a test mock is misconfigured — fix the test).
2. **No benchmark regression >5%.** Compare it/s and peak VRAM against the last matching row in [BENCHMARKS.md](BENCHMARKS.md) (same gpu+model+resolution+steps). A regression >5%: revert the change or justify it in writing in [DECISIONS.md](DECISIONS.md).
3. **Zero new warnings.** Startup log + one generation, clean: no new warning or traceback vs. the baseline. Pre-existing warnings should be documented, not multiplied.
4. **Docs updated.** A change to behavior/interface/architecture must update [ARCHITECTURE.md](ARCHITECTURE.md), [API.md](API.md), or [DECISIONS.md](DECISIONS.md) in the SAME changeset.
5. **STATE.md kept current.** Every work session ends with STATE.md (root, pt-BR) reflecting the real state, backlog, and blockers. (This English tree's [ROADMAP.md](ROADMAP.md) is a periodic restatement, not a substitute for keeping STATE.md itself current.)
6. **Functional on 8GB VRAM.** Minimum supported scenario: Arc A750/A580 (8GB). SDXL at 1024x1024 with tiled VAE must complete without OOM in low-vram mode. A feature that only works with 12GB+ needs a fallback or an explicit gate.

## How to check (quick)

```bash
# 1. Tests
python -m pytest tests/ -q

# 2. JS lint (UI)
npm run lint

# 3. Smoke generation (manual, real GPU)
#    txt2img 512x512/20 steps SD1.5 + 1024x1024 SDXL tiled VAE
#    check: no traceback, it/s recorded in docs/en/BENCHMARKS.md (and docs/pt-BR/BENCHMARKS.md)
```

## Golden rule

A change to `backend/xpu/`, `backend/attention.py`, `backend/memory_management.py`, or `backend/openvino.py` requires a benchmark (gate 2) plus a smoke test on real hardware before it is considered done. A mock does not prove performance.
