# Security Policy

## Reporting a vulnerability

Please **do not** open a public GitHub issue for a security vulnerability.

Instead, use **GitHub's private vulnerability reporting** for this repository:

1. Go to the [Security tab](https://github.com/FellypeMelo/Arc-Forge/security) of this repository.
2. Click **"Report a vulnerability"** to open a private advisory.
3. Describe the issue, the affected file(s)/endpoint(s), and steps to reproduce.

This routes the report privately to the maintainer so we can coordinate a fix before public disclosure.

## Security Model & Controls (v2.2.0)

- **API & MCP Authentication (`--api-token` / `ARC_FORGE_API_TOKEN`):** When started with `--api-token <TOKEN>` or `ARC_FORGE_API_TOKEN`, the Rust Gateway (`rust-ui/src/main.rs`) enforces constant-time Bearer / `X-API-Key` / `?token=` authentication on `/api/*`, `/v1/*`, `/gallery/api/*`, and `/mcp`. Static UI assets and `/gallery/files/*` / `/gallery/thumbs/*` stay directly embeddable by the browser. Always set `--api-token` when binding `--host` beyond `127.0.0.1`.
- **Allowlisted External Hosts & Path Sandboxing:**
  - Civitai proxy/downloader (`rust-ui/src/civitai.rs`) strictly allowlists `civitai.com` and `civitai.red`, sanitizes filenames, enforces extension allowlists, guards against accidental overwrites (`409 Conflict` unless `overwrite=true`), and reads `CIVITAI_API_KEY` from environment when omitted.
  - HuggingFace Hub client (`rust-ui/src/hf.rs`) validates `owner/repo` IDs and relative file paths, prevents path traversal, and reads `HF_TOKEN` from environment when omitted.
  - Gallery (`rust-ui/src/gallery.rs`) and MCP vision/file tools (`rust-ui/src/mcp.rs`) canonicalize and sandbox all reads, deletes, masks (`.masks/`), and references (`.refs/`) inside `outputs/`.
- **Automated Dependency Auditing:** GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs Python tests, Rust tests, and `pip-audit -r requirements_versions.txt` on every push and pull request.

## Supported versions

Arc-Forge publishes tagged releases (starting with `v2.2.0`) alongside rolling `main`. Please report security issues against the latest tagged release or current `main` commit hash.
