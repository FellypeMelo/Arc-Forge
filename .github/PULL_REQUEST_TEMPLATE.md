## What does this change?

<!-- One or two sentences: what problem does this solve, and how? -->

## Area touched

<!-- Check what applies -->
- [ ] `backend/xpu/` (device detection, config, attention, block offload, VAE cache)
- [ ] `backend/openvino.py` (OpenVINO path)
- [ ] `modules/` / `modules_forge/` (UI, request pipeline — upstream-inherited)
- [ ] REST API (`/sdapi/v1/*`)
- [ ] `extensions-builtin/` / `packages_3rdparty/` (vendored — see note below)
- [ ] Docs only (`docs/`, `STATE.md`, `QUALITY.md`, `README*`)
- [ ] Tests only

## Quality gates (see QUALITY.md)

This repository has no CI, so these are self-checked. Check only what you actually ran; if a gate doesn't apply to this change, say why instead of leaving it unchecked with no explanation.

- [ ] `python -m pytest tests/ -x -q` passes locally.
- [ ] `npm run lint` passes (if JS/UI touched).
- [ ] If this touches `backend/xpu/`, `backend/attention.py`, `backend/memory_management.py`, or `backend/openvino.py`: benchmarked against the last matching row in `docs/en/BENCHMARKS.md`/`docs/pt-BR/BENCHMARKS.md` (same GPU/model/resolution/steps), no regression over 5% in it/s or peak VRAM — or the regression is justified in `docs/en/DECISIONS.md`/`docs/pt-BR/DECISIONS.md`.
- [ ] Smoke-tested on real hardware (state which GPU) — or explicitly not applicable/not possible, stated below.
- [ ] Startup + one generation produce no new warnings/tracebacks versus the current baseline.
- [ ] `docs/en/ARCHITECTURE.md`/`docs/pt-BR/ARCHITECTURE.md`, `docs/en/API.md`/`docs/pt-BR/API.md`, or `docs/en/DECISIONS.md`/`docs/pt-BR/DECISIONS.md` updated in this same PR, if behavior/interface/architecture changed.
- [ ] `STATE.md` updated to reflect the real state after this change (backlog, blockers).
- [ ] If this affects the 8GB-VRAM path: confirmed SDXL 1024x1024 with tiled VAE still completes without OOM in low-VRAM mode (or this change doesn't touch that path).

**Hardware used for validation (if any):** <!-- e.g. "Arc B580, driver 32.0.101.xxxx" or "none — mock tests only" -->

## Notes for vendored/upstream code

If this PR touches `extensions-builtin/**`, `packages_3rdparty/**`, `backend/README.md`, or root files owned by upstream (`CHANGELOG.md`, `NEWS.md`, `CITATION.cff`, `LICENSE.txt`), keep the change minimal and clearly flagged as a fork-specific patch — these paths are otherwise left as upstream provides them.

## Anything else reviewers should know?

<!-- Known limitations, follow-up work, things intentionally left out of scope -->
