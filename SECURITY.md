# Security Policy

## Reporting a vulnerability

Please **do not** open a public GitHub issue for a security vulnerability.

Instead, use **GitHub's private vulnerability reporting** for this repository:

1. Go to the [Security tab](https://github.com/FellypeMelo/Arc-Forge/security) of this repository.
2. Click **"Report a vulnerability"** to open a private advisory.
3. Describe the issue, the affected file(s)/endpoint(s), and, if possible, steps to reproduce.

This routes the report privately to the maintainer without disclosing it publicly, and lets us coordinate a fix before any public disclosure. If the report also affects upstream [stable-diffusion-webui-forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) (i.e., it's in code inherited unmodified from upstream, such as most of `modules/` or `extensions-builtin/`), please consider reporting it there as well — this fork does not speak for the upstream project's security process.

## Scope

This repository has no automated dependency scanning or CI of any kind (see [README.md](README.md#testing--ci)). Known, self-reported risk areas worth being aware of when reporting or triaging:

- **Unpinned dependencies.** `requirements_versions.txt` leaves `torch`, `openvino`, and `optimum-intel` unpinned — builds are not reproducible, and a supply-chain issue in a fresh install of any of these would not be caught by anything in this repo.
- **Pillow 9.5.0.** Pinned to an old version with known CVEs (see `requirements_versions.txt`). Bumping it is on the roadmap (see [STATE.md](STATE.md)) but has not happened yet.
- **The REST API (`/sdapi/v1/*`)** is unauthenticated by default; authentication only applies if `--api-auth` is explicitly configured. Do not expose it on an untrusted network without that flag.
- **The OpenVINO path** (`backend/openvino.py`, off by default) is, independent of security, functionally broken end-to-end (see [README.md](README.md#openvino-experimental-and-currently-broken)) and has zero test coverage. Treat any report against it as against effectively unreviewed code.

## Supported versions

This is a solo-maintained fork with no version/release scheme and no CI. There is no "supported versions" table to publish, because there are no tagged releases — only a rolling `main` branch. Report against the commit you're running; include the short commit hash in your report.
