# Arc-Forge Python XPU Backend

Headless multi-architecture diffusion engine for Intel Arc GPUs:

- `server.py` / `backend/server/`: FastAPI XPU worker (`XPURunner`, SSE previews, OpenAI-compatible `/v1/images/generations`)
- `backend/diffusion_engine/`: SD 1.5, SDXL, SD 3.5, FLUX, Chroma, Z-Image, MOSS-Image, Diffusers pipelines
- `backend/xpu/`: Device detection, chunked SDPA attention, CPU-pinned block offload, VRAM planner, prompt cache, tiled diffusion, Spandrel upscaler
- `backend/patcher/`: Model, UNet, VAE (1-pass tiled + OOM fallback), LoRA, and ControlNet patchers
