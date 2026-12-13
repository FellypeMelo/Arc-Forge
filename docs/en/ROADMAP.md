🇬🇧 English | [🇧🇷 Português](../pt-BR/ROADMAP.md)

# ROADMAP — Arc-Forge (v2.2)

Derived from [STATE.md](../../STATE.md).

## Completed Milestones (v2.0 → v2.2)

- **Standalone Pure-XPU Architecture:** Fully independent Intel Arc XPU runtime (`server.py` + `backend/`) paired with the Rust/Axum Liquid Glass Studio (`rust-ui/`).
- **OpenAI Endpoint (`/v1/images/generations`):** Implemented in the Python worker.
- **Native Rust MCP Engine:** Streamable HTTP (`POST /mcp`) and `--mcp-stdio` with 42 tools, 8 resources, 3 templates, and 3 prompts ([MCP.md](../MCP.md)).
- **Civitai + HuggingFace Hub:** Compact search with `trained_words` and `sha256`, `base_models` filter, `HF_TOKEN`/`CIVITAI_API_KEY` env support, HTTP `Range` resume, overwrite guard, and download cancellation.
- **Async Job Queue + Presets + Security:** Shared FIFO queue (`jobs.rs` + SSE `/api/v1/jobs/events`), saved presets (`presets.rs`), Web UI live sync, and optional `--api-token` middleware.

## Next Steps / Pending Work

1. **E2E Validation on Physical Intel Arc GPU (B580 / 8GB):** run `pytest tests/` in the PyTorch XPU `venv` and verify E2E generation (SDXL, Flux, Z-Image, MOSS-Image, Inpaint, Spandrel Upscale, 2K–4K tiled).
2. **Updated Benchmarks:** populate measurements in [BENCHMARKS.md](BENCHMARKS.md).
3. **OpenVINO `CACHE_DIR` & NNCF INT8:** verify compiled OpenVINO blob caching and UNet compression end-to-end on current runtime.
4. **ControlNet / IP-Adapter in v2.2 API:** expose structural conditioning (canny/depth/pose/reference) in `schemas.py` and MCP tools.
