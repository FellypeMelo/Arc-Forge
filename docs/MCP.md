# Arc-Forge Native MCP Engine (v2.2)

Arc-Forge includes a native Rust Model Context Protocol (MCP) engine embedded directly inside `arc-forge-ui`, exposing full control over XPU generation, async job queuing, autonomous mask & comparison creation, VRAM planning, model loading/unloading, Spandrel upscaling, the outputs gallery, Civitai & HuggingFace Hub search/downloads, presets, and worker supervision.

## Transports

1. **Streamable HTTP** (active whenever `./arc-forge.sh` / `arc-forge.bat` runs):
   - Endpoint: `http://127.0.0.1:7860/mcp`
   - `POST /mcp` handles JSON-RPC 2.0 requests (`200 OK` with `Mcp-Session-Id`) and notifications (`202 Accepted`).
   - `GET /mcp` returns `405 Method Not Allowed`; `DELETE /mcp` returns `204 No Content`.

2. **Stdio — Attached to a running Gateway** (recommended when using the Web UI alongside an AI agent; syncs live with the Studio):
   ```bash
   ./rust-ui/target/release/arc-forge-ui --mcp-stdio --mcp-gateway-url http://127.0.0.1:7860
   ```

3. **Stdio — Standalone** (auto-spawns the Python XPU worker on port `7861` unless one is already healthy or `--no-spawn` is passed; all logs go to `stderr`):
   ```bash
   ./rust-ui/target/release/arc-forge-ui --mcp-stdio \
     --python-bin ./venv/bin/python \
     --server-script ./server.py \
     --models-dir ./models \
     --outputs-dir ./outputs
   ```

## Authentication & Environment Variables

- `--api-token <TOKEN>` or `ARC_FORGE_API_TOKEN`: protects `/api/*`, `/v1/*`, `/gallery/api/*`, and `/mcp` with constant-time Bearer / `X-API-Key` / `?token=` verification (static UI assets and `/gallery/files/*` / `/gallery/thumbs/*` stay directly embeddable). `--mcp-stdio --mcp-gateway-url ...` forwards `ARC_FORGE_API_TOKEN` / `--api-token` automatically as `Authorization: Bearer`.
- `CIVITAI_API_KEY`: used automatically by `civitai_search`, `civitai_get_model`, and `civitai_download` when `api_key` is omitted.
- `HF_TOKEN`: used automatically by `hf_search`, `hf_list_files`, and `hf_download` when `token` is omitted.

## Example MCP Client Config

```json
{
  "mcpServers": {
    "arc-forge": {
      "url": "http://127.0.0.1:7860/mcp"
    }
  }
}
```

## Capabilities

- **Tools (42):**
  - **System & VRAM:** `get_health`, `get_memory`, `plan_vram`, `worker_status`, `worker_restart`, `interrupt_generation`
  - **Models & Dependencies:** `list_models`, `list_recipes`, `list_loras`, `list_upscalers`, `load_model`, `unload_model`, `download_dependency`, `list_dependency_downloads`
  - **Generation & Async Queue:** `generate_image`, `upscale_image`, `start_generation`, `start_upscale`, `list_jobs`, `get_job`, `wait_for_job`, `cancel_job`
  - **Vision & Editing:** `create_mask` (writes feathered/inverted PNG masks to `outputs/.masks/`), `compare_images` (2–9 image contact-sheet grid), `save_reference_image` (saves base64 reference into `outputs/.refs/`)
  - **Gallery:** `list_gallery`, `read_gallery_image`, `delete_gallery_image`
  - **Civitai:** `civitai_search` (compact by default with `trained_words` & `sha256`, `base_models`, `tag`), `civitai_get_model`, `civitai_download` (HTTP `Range` resume + overwrite guard), `civitai_downloads`, `civitai_cancel_download`
  - **HuggingFace Hub:** `hf_search`, `hf_list_files`, `hf_download` (HTTP `Range` resume + overwrite guard), `hf_downloads`, `hf_cancel_download`
  - **Presets:** `list_presets`, `save_preset`, `delete_preset`, `run_preset`
- **Resources:** `arcforge://status`, `arcforge://models`, `arcforge://loras`, `arcforge://upscalers`, `arcforge://recipes`, `arcforge://jobs`, `arcforge://presets`, `arcforge://gallery`, plus templates `arcforge://gallery/{rel_path}`, `arcforge://gallery/thumb/{rel_path}`, and `arcforge://gallery/meta/{rel_path}`.
- **Prompts:** `generate_and_refine`, `inpaint_region`, `vram_safe_4k`.
