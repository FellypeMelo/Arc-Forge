[🇬🇧 English](../en/API.md) | 🇧🇷 Português

# API — Arc-Forge

Interface atual: UI Gradio + API REST A1111-style. **Não existe** endpoint OpenAI-compatible (`/v1/images/generations`) — é gap planejado (ver [STATE.md](../../STATE.md)).

## Como sobe

- `webui-user.bat` / `webui.sh` → `launch.py` → `webui.py`.
- UI Gradio: porta 7860 (default).
- API REST: só com flag `--api` (montada no mesmo app FastAPI). `--nowebui` = API pura na porta 7861.
- Auth: só se credenciais de API configuradas (`--api-auth`).

## CLI (flags relevantes p/ Arc)

| Flag | Efeito |
|---|---|
| `--skip-torch-cuda-test` | obrigatório em XPU (sem CUDA) |
| `--always-low-vram` | força modo low-vram (8GB) |
| `--nowebui` | API sem UI, porta 7861 |
| `--api` | habilita /sdapi/v1 junto da UI |

Instalação de torch XPU: `install-pytorch-xpu.bat` (stable ou nightly).

## Endpoints (`modules/api/api.py:235-273`, prefixo `/sdapi/v1`)

### Geração
- `POST /sdapi/v1/txt2img` — principal. JSON: prompt, negative_prompt, steps, width, height, sampler_name, cfg_scale, seed…
- `POST /sdapi/v1/img2img`
- `POST /sdapi/v1/extra-single-image`, `POST /sdapi/v1/extra-batch-images` — upscale/pós

### Controle
- `GET /sdapi/v1/progress` · `POST /interrogate` · `POST /interrupt` · `POST /skip`
- `GET|POST /sdapi/v1/options` — inclui opções Arc (`arc_*`, `openvino_enable`)
- `POST /unload-checkpoint` · `POST /reload-checkpoint`
- `GET /sdapi/v1/memory`

### Catálogo (GET)
`/cmd-flags` `/samplers` `/schedulers` `/upscalers` `/latent-upscale-modes` `/sd-models` `/sd-modules` `/hypernetworks` `/face-restorers` `/realesrgan-models` `/prompt-styles` `/embeddings` `/scripts` `/script-info` `/extensions`

### Admin
- `POST /refresh-embeddings` `/refresh-checkpoints` `/refresh-vae`
- `POST /create/embedding` `/create/hypernetwork`
- `POST /server-kill` `/server-restart` `/server-stop` (gated por flag)

## Exemplo mínimo

```bash
curl -s http://127.0.0.1:7860/sdapi/v1/txt2img \
  -H "Content-Type: application/json" \
  -d '{"prompt":"a red fox, forest","steps":20,"width":512,"height":512}' \
  | python -c "import sys,json,base64;d=json.load(sys.stdin);open('out.png','wb').write(base64.b64decode(d['images'][0]))"
```

## Opções Arc via API

`POST /sdapi/v1/options` aceita: `arc_precision_mode` ("Auto (FP16)" | "FP8 (Turbo)"), `arc_memory_headroom` (MB), `arc_enable_native_attention` (bool), `arc_vae_caching` (bool), `arc_channels_last` (bool), `openvino_enable` (bool, requer reload do checkpoint).

## Futuro planejado (não implementado)

- `POST /v1/images/generations` estilo OpenAI (`prompt`, `n`, `size`, `response_format: b64_json`) → adapter fino sobre `text2imgapi`. Ver backlog em [STATE.md](../../STATE.md).
