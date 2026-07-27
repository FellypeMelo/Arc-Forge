🇬🇧 English | [🇧🇷 Português](../pt-BR/API.md)

# API — Arc-Forge

Current interface: Gradio UI + A1111-style REST API. **There is no** OpenAI-compatible endpoint (`/v1/images/generations`) — it is a planned gap (see [ROADMAP.md](ROADMAP.md)).

## How it starts

- `webui-user.bat` / `webui.sh` → `launch.py` → `webui.py`.
- Gradio UI: port 7860 (default).
- REST API: only with the `--api` flag (mounted on the same FastAPI app). `--nowebui` = API only, port 7861.
- Auth: only if API credentials are configured (`--api-auth`).

## CLI (flags relevant to Arc)

| Flag | Effect |
|---|---|
| `--skip-torch-cuda-test` | required on XPU (no CUDA) |
| `--always-low-vram` | forces low-vram mode (8GB) |
| `--nowebui` | API without UI, port 7861 |
| `--api` | enables /sdapi/v1 alongside the UI |

Installing the XPU build of torch: `install-pytorch-xpu.bat` (stable or nightly).

## Endpoints (`modules/api/api.py:235-273`, prefix `/sdapi/v1`)

### Generation
- `POST /sdapi/v1/txt2img` — the main one. JSON: prompt, negative_prompt, steps, width, height, sampler_name, cfg_scale, seed…
- `POST /sdapi/v1/img2img`
- `POST /sdapi/v1/extra-single-image`, `POST /sdapi/v1/extra-batch-images` — upscale/post-processing

### Control
- `GET /sdapi/v1/progress` · `POST /interrogate` · `POST /interrupt` · `POST /skip`
- `GET|POST /sdapi/v1/options` — includes Arc options (`arc_*`, `openvino_enable`)
- `POST /unload-checkpoint` · `POST /reload-checkpoint`
- `GET /sdapi/v1/memory`

### Catalog (GET)
`/cmd-flags` `/samplers` `/schedulers` `/upscalers` `/latent-upscale-modes` `/sd-models` `/sd-modules` `/hypernetworks` `/face-restorers` `/realesrgan-models` `/prompt-styles` `/embeddings` `/scripts` `/script-info` `/extensions`

### Admin
- `POST /refresh-embeddings` `/refresh-checkpoints` `/refresh-vae`
- `POST /create/embedding` `/create/hypernetwork`
- `POST /server-kill` `/server-restart` `/server-stop` (gated by flag)

## Minimal example

```bash
curl -s http://127.0.0.1:7860/sdapi/v1/txt2img \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a red fox, forest","steps":20,"width":512,"height":512}' \
  | python -c "import sys,json,base64;d=json.load(sys.stdin);open('out.png','wb').write(base64.b64decode(d['images'][0]))"
```

## Arc options via API

`POST /sdapi/v1/options` accepts: `arc_precision_mode` ("Auto (FP16)" | "FP8 (Turbo)"), `arc_memory_headroom` (MB), `arc_enable_native_attention` (bool), `arc_vae_caching` (bool), `arc_channels_last` (bool), `openvino_enable` (bool, requires a checkpoint reload).

## Planned future work (not implemented)

- `POST /v1/images/generations`, OpenAI-style (`prompt`, `n`, `size`, `response_format: b64_json`) → a thin adapter over `text2imgapi`. See the backlog in [ROADMAP.md](ROADMAP.md).
