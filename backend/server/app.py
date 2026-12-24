"""
Arc-Forge Headless FastAPI XPU Worker
=====================================
"""

import asyncio
from contextlib import asynccontextmanager
import os
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.server.runner import XPURunner
from backend.server.schemas import (
    DependencyDownloadRequest,
    GenerateRequest,
    ModelLoadRequest,
    OpenAIImageRequest,
    PlanRequest,
    UpscaleRequest,
)


def create_app(runner: Optional[XPURunner] = None) -> FastAPI:
    state_runner = runner or XPURunner(
        models_dir=os.environ.get("ARC_FORGE_MODELS_DIR"),
        outputs_dir=os.environ.get("ARC_FORGE_OUTPUTS_DIR"),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state_runner.broadcaster.attach_loop(asyncio.get_running_loop())
        yield

    app = FastAPI(title="Arc-Forge XPU Worker", version="2.2.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.runner = state_runner

    @app.get("/api/v1/health")
    def health():
        info = state_runner.get_xpu_info()
        return {
            "status": "ok",
            "xpu_available": info["xpu_available"],
            "arc_model": info["arc_model"],
            "device": info["device"],
            "active_model": state_runner.active_model_name,
            "active_arch": state_runner.active_model_arch,
            "queue_depth": state_runner.queue_depth,
        }

    @app.get("/api/v1/memory")
    def memory():
        return state_runner.get_xpu_info()

    @app.get("/api/v1/models")
    def list_models():
        return {"models": state_runner.list_models()}

    @app.get("/api/v1/recipes")
    def list_recipes():
        return state_runner.get_recipes()

    @app.get("/api/v1/loras")
    def list_loras():
        return {"loras": state_runner.list_loras()}

    @app.get("/api/v1/upscalers")
    def list_upscalers():
        return {"upscalers": state_runner.list_upscalers()}

    @app.post("/api/v1/upscale")
    def upscale(req: UpscaleRequest):
        try:
            return state_runner.upscale(req.model_dump())
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e) or repr(e))

    @app.post("/api/v1/plan")
    def plan(req: PlanRequest):
        try:
            p = state_runner.compute_plan(
                model_name=req.model,
                arch=req.arch,
                model_size_mb=req.model_size_mb,
                width=req.width,
                height=req.height,
                profile=req.profile,
            )
            return p.to_dict()
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/v1/models/load")
    def load_model(req: ModelLoadRequest):
        try:
            return state_runner.load_model(
                req.model,
                compile_unet=req.compile_unet,
            )
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e) or repr(e))

    @app.post("/api/v1/models/unload")
    def unload_model():
        try:
            return state_runner.unload_model()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e) or repr(e))

    @app.post("/api/v1/models/download")
    def download_dep(req: DependencyDownloadRequest):
        return state_runner.start_dependency_download(req.dependency_id, variant=req.variant)

    @app.get("/api/v1/models/downloads")
    def list_dep_downloads():
        return {"downloads": state_runner.list_dependency_downloads()}

    @app.post("/api/v1/generate")
    def generate(req: GenerateRequest):
        try:
            return state_runner.generate(req.model_dump())
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except InterruptedError as e:
            raise HTTPException(status_code=499, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e) or repr(e))

    @app.post("/v1/images/generations")
    def openai_images_generations(req: OpenAIImageRequest):
        try:
            w_str, h_str = req.size.lower().split("x", 1)
            width, height = int(w_str), int(h_str)
        except Exception:
            raise HTTPException(status_code=400, detail=f"Invalid size '{req.size}', expected WxH (e.g. 1024x1024)")

        try:
            res = state_runner.generate(
                {
                    "prompt": req.prompt,
                    "model": req.model,
                    "width": width,
                    "height": height,
                    "batch_size": req.n,
                }
            )
            data = []
            for idx, b64 in enumerate(res["images"]):
                if req.response_format == "url":
                    rel = os.path.relpath(res["paths"][idx], state_runner.outputs_dir)
                    data.append({"url": f"/gallery/files/{rel}"})
                else:
                    data.append({"b64_json": b64})
            return {"created": int(__import__("time").time()), "data": data}
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e) or repr(e))

    @app.post("/api/v1/interrupt")
    def interrupt():
        return state_runner.interrupt()

    @app.get("/api/v1/events")
    async def sse_events():
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        state_runner.broadcaster.add_sse_queue(q)

        async def _stream():
            try:
                yield "data: {\"type\": \"connected\"}\n\n"
                while True:
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"data: {msg}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                state_runner.broadcaster.remove_sse_queue(q)

        return StreamingResponse(_stream(), media_type="text/event-stream")

    @app.websocket("/api/v1/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        state_runner.broadcaster.add_client(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            state_runner.broadcaster.remove_client(ws)
        except Exception:
            state_runner.broadcaster.remove_client(ws)

    return app
