## What does this change?

<!-- One or two sentences: what problem does this solve, and how? -->

## Area touched

<!-- Check what applies -->
- [ ] `rust-ui/` (Axum Web Gateway, Liquid Glass UI, Native MCP Engine, Job Queue, Civitai/HF, Presets)
- [ ] `backend/server/` & `server.py` (Headless FastAPI XPU Worker)
- [ ] `backend/xpu/` & `backend/diffusion_engine/` & `backend/patcher/` (XPU runtime, attention, block offload, architectures)
- [ ] `backend/openvino.py` (Opt-in OpenVINO UNet path)
- [ ] Docs only (`README*`, `docs/`, `STATE.md`, `QUALITY.md`)
- [ ] Tests / CI

## Quality gates (see QUALITY.md)

Check only what you actually ran; if a gate doesn't apply, explain briefly below.

- [ ] `python -m pytest tests/ -m "not e2e" -q` passes locally.
- [ ] `cd rust-ui && cargo test` passes locally.
- [ ] `node --check rust-ui/web/app.js` passes (if Web UI JS was modified).
- [ ] If touching `backend/xpu/`, `backend/attention.py`, `backend/memory_management.py`, or `backend/openvino.py`: benchmarked against `docs/en/BENCHMARKS.md` / `docs/pt-BR/BENCHMARKS.md` with no >5% regression in it/s or peak VRAM (or justified in `DECISIONS.md`).
- [ ] Smoke-tested on real Intel Arc hardware (state GPU model below) — or mock-only tests.
- [ ] Docs (`README*`, `docs/en/*`, `docs/pt-BR/*`, `docs/MCP.md`, `STATE.md`) updated in this PR if behavior or APIs changed.

**Hardware used for validation (if any):** <!-- e.g. "Intel Arc B580 12GB" or "none — unit/mock tests only" -->

## Anything else reviewers should know?

<!-- Known limitations, follow-up work, things out of scope -->
