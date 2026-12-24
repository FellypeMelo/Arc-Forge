"""
Arc-Forge Headless XPU Runner
=============================
Coordinates model loading, VRAM planning, LoRA patching, multi-architecture
sampling (SD1.5, SDXL, Flux, Chroma, Z-Image, MOSS-Image, Diffusers),
tiled big-image generation, PNG metadata saving, and WebSocket/SSE event streaming.
"""

import asyncio
import base64
import inspect
from io import BytesIO
import json
import os
import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional
from PIL import Image, PngImagePlugin

from backend.models_registry import (
    DEFAULT_RECIPES_PATH,
    download_dependency,
    load_recipes,
    scan_loras,
    scan_models,
)
from backend.xpu.vram_planner import GenerationPlan, StageIsolator, plan_generation


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _evict_forge_stage(patcher: Any, module: Any) -> None:
    """Unload a Forge ModelPatcher cleanly from memory_management before CPU eviction so future passes reload to XPU."""
    if patcher is not None:
        try:
            from backend import memory_management

            for i in range(len(memory_management.current_loaded_models) - 1, -1, -1):
                lm = memory_management.current_loaded_models[i]
                if lm.model is patcher or (module is not None and getattr(lm.model, "model", None) is module):
                    popped = memory_management.current_loaded_models.pop(i)
                    popped.model_unload()
        except Exception:
            pass
    StageIsolator.evict_module(module)


def _extract_kmodel_conds(cond_obj: Any, device: Any = None):
    """Map Forge engine conditioning dicts (with `crossattn` / `vector`) to `KModel.apply_model` kwargs (`y`)."""
    if not isinstance(cond_obj, dict):
        c = cond_obj.to(device) if (device is not None and hasattr(cond_obj, "to")) else cond_obj
        return c, {}
    c_in = cond_obj.get("crossattn")
    if device is not None and hasattr(c_in, "to"):
        c_in = c_in.to(device)
    extra: Dict[str, Any] = {}
    for k, v in cond_obj.items():
        if k == "crossattn" or v is None:
            continue
        dst_key = "y" if k == "vector" else k
        if device is not None and hasattr(v, "to"):
            v = v.to(device)
        extra[dst_key] = v
    return c_in, extra


class EventBroadcaster:
    """Thread-safe async WebSocket + SSE event hub."""

    def __init__(self):
        self._clients = set()
        self._sse_queues = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.Lock()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def has_listeners(self) -> bool:
        with self._lock:
            return bool(self._clients or self._sse_queues)

    def add_client(self, ws) -> None:
        with self._lock:
            self._clients.add(ws)

    def remove_client(self, ws) -> None:
        with self._lock:
            self._clients.discard(ws)

    def add_sse_queue(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._sse_queues.add(q)

    def remove_sse_queue(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._sse_queues.discard(q)

    def emit(self, event_type: str, payload: Dict[str, Any]) -> None:
        message = json.dumps({"type": event_type, **payload}, ensure_ascii=False)
        with self._lock:
            clients = list(self._clients)
            sse_queues = list(self._sse_queues)
        if (not clients and not sse_queues) or self._loop is None or self._loop.is_closed():
            return

        async def _send_all():
            for q in sse_queues:
                try:
                    q.put_nowait(message)
                except Exception:
                    pass
            dead = []
            for ws in clients:
                try:
                    await ws.send_text(message)
                except Exception:
                    dead.append(ws)
            if dead:
                with self._lock:
                    for ws in dead:
                        self._clients.discard(ws)

        try:
            asyncio.run_coroutine_threadsafe(_send_all(), self._loop)
        except Exception:
            pass


def _decode_b64_image(b64_str: str) -> Image.Image:
    raw = b64_str.split(",", 1)[-1]
    return Image.open(BytesIO(base64.b64decode(raw))).convert("RGB")


def _encode_image_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _save_output_png(
    img: Image.Image,
    outputs_dir: str,
    seed: int,
    params_text: str,
    meta_dict: Dict[str, Any],
) -> str:
    day_dir = os.path.join(outputs_dir, time.strftime("%Y-%m-%d"))
    os.makedirs(day_dir, exist_ok=True)
    ts = int(time.time() * 1000)
    filename = f"arc_{ts}_{seed}.png"
    full_path = os.path.join(day_dir, filename)

    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("parameters", params_text)
    pnginfo.add_text("arc_forge_meta", json.dumps(meta_dict, ensure_ascii=False))
    img.save(full_path, format="PNG", pnginfo=pnginfo)
    return full_path


class XPURunner:
    def __init__(
        self,
        models_dir: Optional[str] = None,
        outputs_dir: Optional[str] = None,
        recipes_path: str = DEFAULT_RECIPES_PATH,
    ):
        root = _repo_root()
        self.models_dir = models_dir or os.path.join(root, "models")
        self.lora_dir = os.path.join(self.models_dir, "Lora")
        self.shared_dir = os.path.join(self.models_dir, "shared")
        self.embedding_dir = os.path.join(self.models_dir, "embeddings")
        self.outputs_dir = outputs_dir or os.path.join(root, "outputs")
        self.recipes_path = recipes_path

        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.lora_dir, exist_ok=True)
        os.makedirs(self.shared_dir, exist_ok=True)
        os.makedirs(self.embedding_dir, exist_ok=True)
        os.makedirs(self.outputs_dir, exist_ok=True)

        from backend import args as backend_args

        backend_args.dynamic_args["embedding_dir"] = self.embedding_dir

        self.gpu_lock = threading.Lock()
        self.interrupt_event = threading.Event()
        self.broadcaster = EventBroadcaster()
        self.dependency_downloads: Dict[str, dict] = {}
        self._dep_lock = threading.Lock()

        self.active_model_name: Optional[str] = None
        self.active_model_arch: str = "unknown"
        self.active_engine: Optional[Any] = None
        self.active_compiled: bool = False
        self._applied_lora_sig: Optional[tuple] = None
        self.queue_depth: int = 0

    def get_xpu_info(self) -> Dict[str, Any]:
        try:
            import torch
            from backend.xpu.device import get_arc_model, is_xpu_available
            from backend.xpu.memory import get_memory_stats
            from backend.xpu.stats import get_xpu_fragmentation_stats

            xpu_ok = is_xpu_available()
            arc_model = get_arc_model() if xpu_ok else None
            mem = get_memory_stats() if xpu_ok else {"available": False, "total_mb": 0.0, "free_mb": 0.0, "used_mb": 0.0}
            frag = (
                get_xpu_fragmentation_stats(torch.device("xpu", torch.xpu.current_device()))
                if xpu_ok
                else {"factor": 0.0, "reserved_mb": 0.0, "active_mb": 0.0, "free_internal_mb": 0.0}
            )
            return {
                "xpu_available": xpu_ok,
                "arc_model": arc_model,
                "device": f"Intel Arc {arc_model}" if arc_model else ("xpu" if xpu_ok else "cpu"),
                "memory": mem,
                "fragmentation": frag,
            }
        except Exception as e:
            return {
                "xpu_available": False,
                "arc_model": None,
                "device": "cpu",
                "memory": {"available": False, "error": str(e), "total_mb": 0.0, "free_mb": 0.0, "used_mb": 0.0},
                "fragmentation": {"factor": 0.0, "reserved_mb": 0.0, "active_mb": 0.0, "free_internal_mb": 0.0},
            }

    def list_models(self) -> List[dict]:
        info = self.get_xpu_info()
        total_gb = float(info["memory"].get("total_mb", 0.0)) / 1024.0 or 12.0
        entries = scan_models(self.models_dir, self.shared_dir, total_vram_gb=total_gb, recipes_path=self.recipes_path)
        return [e.to_dict() for e in entries]

    def list_loras(self) -> List[dict]:
        return scan_loras(self.lora_dir)

    def list_upscalers(self) -> List[dict]:
        from backend.xpu.upscaler import scan_upscalers

        return scan_upscalers(self.models_dir)

    def _resolve_upscaler_path(self, model_name: Optional[str]) -> Optional[str]:
        if not model_name:
            return None
        ups = {u["name"]: u["path"] for u in self.list_upscalers()}
        return ups.get(model_name, model_name if os.path.isfile(model_name) else None)

    def upscale(self, req_dict: dict) -> dict:
        from backend.xpu.upscaler import upscale_image_tiled

        img = _decode_b64_image(req_dict["image_b64"])
        model_name = req_dict.get("model")
        model_path = self._resolve_upscaler_path(model_name)

        with self.gpu_lock:
            out_img = upscale_image_tiled(
                img,
                model_path=model_path,
                scale=float(req_dict.get("scale", 2.0)),
                tile_size=int(req_dict.get("tile_size", 384)),
                overlap=int(req_dict.get("overlap", 32)),
            )
            seed = int(time.time()) % 1000000
            meta = {"upscaled_from": img.size, "upscaled_to": out_img.size, "model": model_name or "lanczos"}
            out_path = _save_output_png(out_img, self.outputs_dir, seed, f"Upscale {out_img.size[0]}x{out_img.size[1]}", meta)
            return {
                "image": _encode_image_b64(out_img),
                "path": out_path,
                "width": out_img.size[0],
                "height": out_img.size[1],
            }

    def get_recipes(self) -> dict:
        return load_recipes(self.recipes_path)

    def compute_plan(
        self,
        model_name: Optional[str] = None,
        arch: Optional[str] = None,
        model_size_mb: Optional[float] = None,
        width: int = 1024,
        height: int = 1024,
        profile: str = "auto",
    ) -> GenerationPlan:
        models = self.list_models()
        chosen = None
        if model_name:
            chosen = next((m for m in models if m["name"] == model_name or m["path"] == model_name), None)
        elif self.active_model_name:
            chosen = next((m for m in models if m["name"] == self.active_model_name), None)
        elif models:
            chosen = models[0]

        resolved_arch = arch or (chosen["arch"] if chosen else self.active_model_arch or "sdxl")
        resolved_size = model_size_mb if model_size_mb is not None else (chosen["size_mb"] if chosen else 6500.0)

        info = self.get_xpu_info()
        mem = info["memory"]
        total_mb = float(mem.get("total_mb") or 12288.0)
        free_mb = float(mem.get("free_mb") or total_mb * 0.85)
        return plan_generation(
            free_vram_mb=free_mb,
            total_vram_mb=total_mb,
            arch=resolved_arch,
            model_size_mb=resolved_size,
            width=width,
            height=height,
            profile=profile,
        )

    def _resolve_model_entry(self, model_name: Optional[str]) -> dict:
        models = self.list_models()
        if not models:
            raise FileNotFoundError(
                f"No models found in {self.models_dir}. Place a .safetensors, .gguf, or Diffusers folder in models/."
            )
        if not model_name:
            return models[0]
        match = next((m for m in models if m["name"] == model_name or os.path.basename(m["path"]) == model_name), None)
        if match is None:
            raise FileNotFoundError(f"Model '{model_name}' not found in {self.models_dir}")
        return match

    def load_model(
        self,
        model_name: str,
        plan: Optional[GenerationPlan] = None,
        compile_unet: bool = False,
    ) -> dict:
        entry = self._resolve_model_entry(model_name)
        with self.gpu_lock:
            if (
                self.active_engine is not None
                and self.active_model_name == entry["name"]
                and self.active_compiled == compile_unet
            ):
                return {"status": "already_loaded", "model": entry["name"], "arch": entry["arch"]}

            self.unload_active_model()
            self.broadcaster.emit("status", {"stage": "loading_model", "model": entry["name"], "arch": entry["arch"]})

            if entry["arch"] in ("anima", "anima_turbo"):
                from backend.diffusion_engine.anima import AnimaEngine

                engine = AnimaEngine(
                    entry["path"],
                    shared_dir=self.shared_dir,
                    is_turbo=(entry["arch"] == "anima_turbo"),
                )
                engine.load(plan=plan)
                self.active_engine = engine
            elif entry["format"] == "diffusers":
                from backend.diffusion_engine.diffusers_generic import GenericDiffusersEngine

                engine = GenericDiffusersEngine(entry["path"])
                engine.load(plan=plan)
                self.active_engine = engine
            else:
                from backend import loader

                engine = loader.forge_loader(entry["path"])
                if engine is None:
                    raise RuntimeError(f"Failed to load model architecture for {entry['name']}")
                self.active_engine = engine

            if hasattr(self.active_engine, "forge_objects") and self.active_engine.forge_objects is not None:
                try:
                    from backend.operations_xpu import enable_channels_last_if_xpu

                    fo = self.active_engine.forge_objects
                    if fo.unet is not None and hasattr(fo.unet, "model"):
                        enable_channels_last_if_xpu(getattr(fo.unet.model, "diffusion_model", None))
                    if fo.vae is not None:
                        enable_channels_last_if_xpu(getattr(fo.vae, "first_stage_model", None))
                except Exception:
                    pass

            if compile_unet:
                try:
                    import torch

                    if hasattr(self.active_engine, "forge_objects") and self.active_engine.forge_objects.unet is not None:
                        dm = self.active_engine.forge_objects.unet.model.diffusion_model
                        self.active_engine.forge_objects.unet.model.diffusion_model = torch.compile(dm, mode="default")
                except Exception as e:
                    print(f"[Arc-Forge] torch.compile skipped: {e}")

            self.active_model_name = entry["name"]
            self.active_model_arch = entry["arch"]
            self.active_compiled = compile_unet
            self._applied_lora_sig = ()
            self.broadcaster.emit("status", {"stage": "ready", "model": entry["name"], "arch": entry["arch"]})
            return {"status": "loaded", "model": entry["name"], "arch": entry["arch"]}

    def unload_active_model(self) -> None:
        self._applied_lora_sig = None
        if self.active_engine is None:
            self.active_model_name = None
            self.active_model_arch = None
            self.active_compiled = False
            return
        try:
            if hasattr(self.active_engine, "unload"):
                self.active_engine.unload()
            elif hasattr(self.active_engine, "forge_objects") and self.active_engine.forge_objects is not None:
                fo = self.active_engine.forge_objects
                _evict_forge_stage(getattr(fo.clip, "patcher", None) if fo.clip else None, getattr(fo.clip, "cond_stage_model", None) if fo.clip else None)
                _evict_forge_stage(fo.unet, getattr(fo.unet, "model", None) if fo.unet else None)
                _evict_forge_stage(getattr(fo.vae, "patcher", None) if fo.vae else None, getattr(fo.vae, "first_stage_model", None) if fo.vae else None)
        finally:
            self.active_engine = None
            self.active_model_name = None
            self.active_model_arch = None
            self.active_compiled = False
            StageIsolator.flush_vram()

    def unload_model(self) -> dict:
        with self.gpu_lock:
            prev = self.active_model_name
            self.unload_active_model()
            self.broadcaster.emit("status", {"stage": "idle", "model": None, "arch": None})
            return {"status": "unloaded", "previous_model": prev}

    @staticmethod
    def _invalidate_block_manager(fo: Any) -> None:
        unet = getattr(fo, "unet", None)
        dm = getattr(getattr(unet, "model", None), "diffusion_model", None) if unet is not None else None
        bm = getattr(dm, "_xpu_block_manager", None) if dm is not None else None
        if bm is not None and hasattr(bm, "invalidate_cache"):
            bm.invalidate_cache()

    def _apply_loras(self, engine: Any, lora_specs: List[dict]) -> None:
        resolved = []
        if lora_specs:
            available = {item["name"]: item for item in self.list_loras()}
            for spec in lora_specs:
                name = spec["name"]
                item = available.get(name) or available.get(os.path.splitext(name)[0])
                if item is not None:
                    resolved.append({"path": item["path"], "name": item["name"], "weight": float(spec.get("weight", 1.0))})

        sig = tuple((item["path"], round(item["weight"], 4)) for item in resolved)
        if sig == self._applied_lora_sig:
            return

        if hasattr(engine, "apply_loras"):
            engine.apply_loras(resolved)
            self._applied_lora_sig = sig
            return

        if not hasattr(engine, "forge_objects_original"):
            return

        fo = engine.forge_objects_original.shallow_copy()
        if not resolved:
            if self._applied_lora_sig:
                self._invalidate_block_manager(getattr(engine, "forge_objects", fo))
            engine.forge_objects = fo
            self._applied_lora_sig = ()
            return

        from backend.patcher.lora import load_lora, model_lora_keys_clip, model_lora_keys_unet
        from backend.utils import load_torch_file

        unet = fo.unet
        clip = fo.clip
        for item in resolved:
            lora_sd = load_torch_file(item["path"], safe_load=True)
            unet_keys = model_lora_keys_unet(unet.model) if unet is not None else {}
            clip_keys = model_lora_keys_clip(clip.cond_stage_model) if clip is not None else {}
            lora_unet, rem = load_lora(lora_sd, unet_keys)
            lora_clip, _ = load_lora(rem, clip_keys)
            if unet is not None and lora_unet:
                unet = unet.clone()
                unet.add_patches(filename=item["path"], patches=lora_unet, strength_patch=item["weight"])
            if clip is not None and lora_clip:
                clip = clip.clone()
                clip.add_patches(filename=item["path"], patches=lora_clip, strength_patch=item["weight"])
        self._invalidate_block_manager(fo)
        engine.forge_objects = fo
        engine.forge_objects.unet = unet
        engine.forge_objects.clip = clip
        self._applied_lora_sig = sig

    def interrupt(self) -> dict:
        self.interrupt_event.set()
        self.broadcaster.emit("status", {"stage": "interrupting"})
        return {"interrupted": True}

    def start_dependency_download(self, dependency_id: str, variant: str = "q4") -> dict:
        with self._dep_lock:
            self.dependency_downloads[dependency_id] = {
                "dependency_id": dependency_id,
                "variant": variant,
                "status": "downloading",
                "progress": 0.0,
                "message": "Starting...",
                "path": None,
                "error": None,
                "updated_at": time.time(),
            }

        def _worker():
            try:
                def _cb(dep_id: str, progress: float, message: str):
                    with self._dep_lock:
                        entry = self.dependency_downloads.get(dep_id)
                        if entry is not None:
                            entry["progress"] = float(progress)
                            entry["message"] = message
                            entry["updated_at"] = time.time()
                    self.broadcaster.emit("download", {"dependency_id": dep_id, "progress": progress, "message": message})

                out = download_dependency(
                    dependency_id,
                    variant=variant,
                    shared_dir=self.shared_dir,
                    recipes_path=self.recipes_path,
                    progress_cb=_cb,
                )
                with self._dep_lock:
                    entry = self.dependency_downloads.get(dependency_id)
                    if entry is not None:
                        entry["status"] = "done"
                        entry["progress"] = 1.0
                        entry["message"] = "Completed"
                        entry["path"] = out
                        entry["updated_at"] = time.time()
                self.broadcaster.emit("download", {"dependency_id": dependency_id, "progress": 1.0, "done": True, "path": out})
            except Exception as e:
                with self._dep_lock:
                    entry = self.dependency_downloads.get(dependency_id)
                    if entry is not None:
                        entry["status"] = "error"
                        entry["error"] = str(e)
                        entry["updated_at"] = time.time()
                self.broadcaster.emit("download", {"dependency_id": dependency_id, "error": str(e), "done": True})

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "dependency_id": dependency_id, "variant": variant}

    def list_dependency_downloads(self) -> list:
        with self._dep_lock:
            items = [dict(v) for v in self.dependency_downloads.values()]
        items.sort(key=lambda d: d.get("updated_at", 0.0), reverse=True)
        return items

    def generate(self, req_dict: dict) -> dict:
        self.queue_depth += 1
        started = time.perf_counter()
        try:
            self.interrupt_event.clear()
            width = int(req_dict.get("width", 1024))
            height = int(req_dict.get("height", 1024))
            steps = int(req_dict.get("steps", 20))
            cfg_scale = float(req_dict.get("cfg_scale", 6.5))
            seed = int(req_dict.get("seed", -1))
            if seed < 0:
                seed = random.randint(0, 2**31 - 1)
            prompt = str(req_dict.get("prompt", ""))
            negative_prompt = str(req_dict.get("negative_prompt", ""))
            profile = str(req_dict.get("vram_profile", "auto"))
            model_name = req_dict.get("model") or self.active_model_name
            loras = req_dict.get("loras") or []
            moss_layout = req_dict.get("moss_layout") or []
            upscale_factor = float(req_dict.get("upscale_factor", 1.0))
            hires_upscaler = req_dict.get("hires_upscaler") or None
            hires_steps = int(req_dict.get("hires_steps", 0) or 0)
            hires_denoise = float(req_dict.get("hires_denoise", 0.42))
            batch_size = max(1, min(8, int(req_dict.get("batch_size", 1) or 1)))
            batch_count = max(1, min(32, int(req_dict.get("batch_count", 1) or 1)))

            plan = self.compute_plan(model_name=model_name, width=width, height=height, profile=profile)
            if req_dict.get("tiled_vae") is not None:
                plan.tiled_vae = "single_pass" if req_dict["tiled_vae"] else "off"
            if req_dict.get("tiled_diffusion") is not None:
                plan.tiled_diffusion = bool(req_dict["tiled_diffusion"])

            entry = self._resolve_model_entry(model_name)
            self.load_model(
                entry["name"],
                plan=plan,
                compile_unet=bool(req_dict.get("compile_unet", False)),
            )

            with self.gpu_lock:
                self.broadcaster.emit(
                    "progress",
                    {"step": 0, "total_steps": steps, "progress": 0.0, "batch_count": batch_count, "plan": plan.to_dict()},
                )
                engine = self.active_engine
                self._apply_loras(engine, loras)

                all_saved_paths: List[str] = []
                all_b64_images: List[str] = []
                all_seeds: List[int] = []
                last_meta_dict: Dict[str, Any] = {}
                lora_str = ", ".join(f"<lora:{l['name']}:{l.get('weight', 1.0)}>" for l in loras)
                hires_str = f", Hires.fix: {upscale_factor:g}x" if upscale_factor > 1.01 else ""

                for batch_idx in range(batch_count):
                    if self.interrupt_event.is_set():
                        if all_b64_images:
                            break
                        raise InterruptedError("Generation interrupted by user")

                    batch_seed = seed + batch_idx * batch_size
                    if batch_count > 1:
                        self.broadcaster.emit("status", {"stage": f"Batch {batch_idx + 1}/{batch_count}…"})

                    try:
                        pil_images: List[Image.Image] = []
                        if hasattr(engine, "generate"):
                            def _step_cb(pipe, step_idx, timestep, callback_kwargs):
                                if self.interrupt_event.is_set():
                                    raise InterruptedError("Generation interrupted by user")
                                kw = callback_kwargs if isinstance(callback_kwargs, dict) else {}
                                total_s = max(1, int(kw.get("total_steps") or steps))
                                self.broadcaster.emit(
                                    "progress",
                                    {
                                        "step": step_idx + 1,
                                        "total_steps": total_s,
                                        "progress": round((step_idx + 1) / total_s, 3),
                                    },
                                )
                                if self.broadcaster.has_listeners():
                                    preview_b64 = kw.get("preview_b64")
                                    if (
                                        not preview_b64
                                        and kw.get("latents") is not None
                                        and (step_idx == 0 or step_idx % max(1, total_s // 8) == 0 or step_idx == total_s - 1)
                                    ):
                                        preview_b64 = self._latent_to_preview_b64(kw["latents"])
                                    if preview_b64:
                                        self.broadcaster.emit(
                                            "preview",
                                            {"image_b64": preview_b64, "step": step_idx + 1, "total_steps": total_s},
                                        )
                                return callback_kwargs

                            _step_cb.want_preview = self.broadcaster.has_listeners

                            gen_params = inspect.signature(engine.generate).parameters
                            extra_kwargs: Dict[str, Any] = {}
                            if "init_image_b64" in gen_params and req_dict.get("init_image_b64") is not None:
                                extra_kwargs["init_image_b64"] = req_dict.get("init_image_b64")
                            if "mask_image_b64" in gen_params and req_dict.get("mask_image_b64") is not None:
                                extra_kwargs["mask_image_b64"] = req_dict.get("mask_image_b64")
                            if "denoising_strength" in gen_params and req_dict.get("denoising_strength") is not None:
                                extra_kwargs["denoising_strength"] = float(req_dict.get("denoising_strength", 0.75))
                            if "tiled_diffusion" in gen_params:
                                extra_kwargs["tiled_diffusion"] = bool(plan.tiled_diffusion)
                            if "diffusion_tile_size" in gen_params:
                                extra_kwargs["diffusion_tile_size"] = int(plan.diffusion_tile_size)

                            for sub_i in range(batch_size):
                                pil_images.extend(
                                    engine.generate(
                                        prompt=prompt,
                                        negative_prompt=negative_prompt,
                                        width=width,
                                        height=height,
                                        steps=steps,
                                        cfg_scale=cfg_scale,
                                        seed=batch_seed + sub_i,
                                        callback_on_step_end=_step_cb,
                                        **extra_kwargs,
                                    )
                                )
                        else:
                            pil_images = self._run_forge_engine(
                                engine=engine,
                                prompt=prompt,
                                negative_prompt=negative_prompt,
                                width=width,
                                height=height,
                                steps=steps,
                                cfg_scale=cfg_scale,
                                seed=batch_seed,
                                sampler=str(req_dict.get("sampler", "auto")),
                                batch_size=batch_size,
                                plan=plan,
                                arch=entry["arch"],
                                moss_layout=moss_layout,
                                init_image_b64=req_dict.get("init_image_b64"),
                                mask_image_b64=req_dict.get("mask_image_b64"),
                                denoising_strength=float(req_dict.get("denoising_strength", 0.75)),
                            )

                        final_w, final_h = width, height
                        if upscale_factor > 1.01 and pil_images:
                            from backend.xpu.upscaler import upscale_image_tiled

                            hi_w = max(64, round((width * upscale_factor) / 64) * 64)
                            hi_h = max(64, round((height * upscale_factor) / 64) * 64)
                            up_path = self._resolve_upscaler_path(hires_upscaler)
                            self.broadcaster.emit("status", {"stage": f"Upscaling {upscale_factor:g}×…"})
                            upscaled_list: List[Image.Image] = []
                            for img in pil_images:
                                if self.interrupt_event.is_set():
                                    raise InterruptedError("Generation interrupted by user")
                                up_img = upscale_image_tiled(img, model_path=up_path, scale=upscale_factor)
                                if up_img.size != (hi_w, hi_h):
                                    up_img = up_img.resize((hi_w, hi_h), Image.Resampling.LANCZOS)
                                upscaled_list.append(up_img)

                            resolved_hi_steps = hires_steps if hires_steps > 0 else max(4, min(14, round(steps * 0.45)))
                            sched_hi_steps = max(resolved_hi_steps + 1, int(round(resolved_hi_steps / max(0.1, hires_denoise))))
                            hi_profile = "big_image" if max(hi_w, hi_h) >= 1536 else profile
                            hi_plan = self.compute_plan(model_name=entry["name"], width=hi_w, height=hi_h, profile=hi_profile)
                            self.broadcaster.emit("status", {"stage": f"Refining high-res ({hi_w}×{hi_h})…"})
                            refined_list: List[Image.Image] = []

                            if hasattr(engine, "generate"):
                                gen_params = inspect.signature(engine.generate).parameters
                                if "init_image_b64" in gen_params and hires_denoise > 0.01:
                                    use_hi_tiled = bool(hi_plan.tiled_diffusion or (hi_w * hi_h > 1536 * 1536) or max(hi_w, hi_h) >= 2048)
                                    for up_i, up_img in enumerate(upscaled_list):
                                        if self.interrupt_event.is_set():
                                            raise InterruptedError("Generation interrupted by user")
                                        hi_extra: Dict[str, Any] = {
                                            "init_image_b64": _encode_image_b64(up_img),
                                            "mask_image_b64": None,
                                            "denoising_strength": hires_denoise,
                                        }
                                        if "tiled_diffusion" in gen_params:
                                            hi_extra["tiled_diffusion"] = use_hi_tiled
                                        if "diffusion_tile_size" in gen_params:
                                            hi_extra["diffusion_tile_size"] = int(hi_plan.diffusion_tile_size)
                                        refined_list.extend(
                                            engine.generate(
                                                prompt=prompt,
                                                negative_prompt=negative_prompt,
                                                width=hi_w,
                                                height=hi_h,
                                                steps=sched_hi_steps,
                                                cfg_scale=cfg_scale,
                                                seed=batch_seed + up_i,
                                                callback_on_step_end=_step_cb,
                                                **hi_extra,
                                            )
                                        )
                                    pil_images = refined_list
                                else:
                                    pil_images = upscaled_list
                            else:
                                for up_i, up_img in enumerate(upscaled_list):
                                    refined = self._run_forge_engine(
                                        engine=engine,
                                        prompt=prompt,
                                        negative_prompt=negative_prompt,
                                        width=hi_w,
                                        height=hi_h,
                                        steps=sched_hi_steps,
                                        cfg_scale=cfg_scale,
                                        seed=batch_seed + up_i,
                                        sampler=str(req_dict.get("sampler", "auto")),
                                        batch_size=1,
                                        plan=hi_plan,
                                        arch=entry["arch"],
                                        moss_layout=moss_layout,
                                        init_image_b64=_encode_image_b64(up_img),
                                        mask_image_b64=None,
                                        denoising_strength=hires_denoise,
                                    )
                                    refined_list.extend(refined)
                                pil_images = refined_list
                            final_w, final_h = hi_w, hi_h

                        for img_i, img in enumerate(pil_images):
                            img_seed = batch_seed + img_i
                            params_text = (
                                f"{prompt} {lora_str}".strip()
                                + f"\nNegative prompt: {negative_prompt}\n"
                                + f"Steps: {steps}, Sampler: {req_dict.get('sampler', 'Euler a')}, CFG scale: {cfg_scale}, "
                                + f"Seed: {img_seed}, Size: {final_w}x{final_h}, Model: {entry['name']}{hires_str}"
                            )
                            meta_dict = {
                                "prompt": prompt,
                                "negative_prompt": negative_prompt,
                                "model": entry["name"],
                                "arch": entry["arch"],
                                "loras": loras,
                                "steps": steps,
                                "cfg_scale": cfg_scale,
                                "seed": img_seed,
                                "width": final_w,
                                "height": final_h,
                                "sampler": req_dict.get("sampler", "Euler a"),
                                "batch_size": batch_size,
                                "batch_count": batch_count,
                                "upscale_factor": upscale_factor,
                                "hires_upscaler": hires_upscaler,
                                "hires_steps": hires_steps,
                                "hires_denoise": hires_denoise,
                                "moss_layout": moss_layout,
                                "plan": plan.to_dict(),
                            }
                            all_saved_paths.append(_save_output_png(img, self.outputs_dir, img_seed, params_text, meta_dict))
                            all_b64_images.append(_encode_image_b64(img))
                            all_seeds.append(img_seed)
                            last_meta_dict = meta_dict
                    except InterruptedError:
                        if all_b64_images:
                            break
                        raise

                elapsed = round(time.perf_counter() - started, 3)
                self.broadcaster.emit("progress", {"step": steps, "total_steps": steps, "progress": 1.0, "done": True})
                return {
                    "images": all_b64_images,
                    "paths": all_saved_paths,
                    "seed": all_seeds[0] if all_seeds else seed,
                    "seeds": all_seeds,
                    "batch_size": batch_size,
                    "batch_count": batch_count,
                    "elapsed_s": elapsed,
                    "plan": plan.to_dict(),
                    "metadata": last_meta_dict,
                }
        finally:
            self.queue_depth = max(0, self.queue_depth - 1)

    @staticmethod
    def _latent_to_preview_b64(latent) -> Optional[str]:
        """Fast ~1ms linear latent->RGB preview for live SSE streaming (4ch, 16ch, and 5D video/image latents)."""
        try:
            import torch

            x = latent[0].detach().float().cpu()
            is_5d = x.ndim == 4  # original tensor was (B, C, T, H, W)
            if is_5d:
                x = x[:, 0]
            c = x.shape[0]
            if c == 4:
                weights = torch.tensor(
                    [
                        [0.298, 0.207, 0.208],
                        [0.187, 0.286, 0.173],
                        [-0.158, 0.189, 0.264],
                        [-0.184, -0.271, -0.473],
                    ],
                    dtype=torch.float32,
                )
                rgb = torch.einsum("chw,cd->hwd", x, weights) + 0.5
            elif c == 16:
                if is_5d:
                    # Wan2.1 / Qwen 16ch latent -> RGB approximate projection
                    weights = torch.tensor(
                        [
                            [-0.1299, -0.1692, 0.2932],
                            [0.0671, 0.0406, 0.0442],
                            [0.3568, 0.3148, 0.1743],
                            [0.0372, -0.2344, -0.1420],
                            [0.0313, 0.0189, -0.0328],
                            [0.0296, -0.0956, -0.0665],
                            [-0.3477, -0.4059, -0.2925],
                            [0.0166, 0.1902, 0.1975],
                            [-0.0412, 0.0267, -0.1364],
                            [-0.1293, 0.0740, 0.1636],
                            [0.0680, 0.3019, 0.1128],
                            [0.0032, 0.0581, 0.0639],
                            [-0.1251, 0.0927, 0.1699],
                            [0.0060, -0.0633, 0.0005],
                            [0.3477, 0.2275, 0.2950],
                            [0.1984, 0.2133, -0.0439],
                        ],
                        dtype=torch.float32,
                    )
                else:
                    # Flux / SD3 16ch latent -> RGB approximate projection
                    weights = torch.tensor(
                        [
                            [-0.0346, 0.0244, 0.0681],
                            [0.0034, 0.0210, 0.0792],
                            [0.0275, -0.0668, -0.0433],
                            [-0.0174, 0.0160, 0.0617],
                            [0.0859, 0.0721, 0.0329],
                            [0.0004, 0.0383, 0.0115],
                            [0.0405, 0.0861, 0.0915],
                            [-0.0236, -0.0185, -0.0259],
                            [-0.0245, 0.0250, 0.1180],
                            [0.1008, 0.0755, -0.0421],
                            [-0.0515, 0.0201, 0.0011],
                            [0.0428, -0.0012, -0.0036],
                            [0.0817, 0.0765, 0.0749],
                            [-0.1264, -0.0522, -0.1102],
                            [-0.0280, -0.0881, -0.0499],
                            [-0.1262, -0.0982, -0.0778],
                        ],
                        dtype=torch.float32,
                    )
                rgb = torch.einsum("chw,cd->hwd", x, weights)
                lo, hi = rgb.amin(), rgb.amax()
                if (hi - lo) > 1e-5:
                    rgb = (rgb - lo) / (hi - lo)
                else:
                    rgb = rgb * 0.2 + 0.5
            else:
                rgb = x[:3].permute(1, 2, 0) * 0.22 + 0.5
            rgb = (rgb.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
            img = Image.fromarray(rgb)
            img.thumbnail((384, 384), Image.Resampling.BILINEAR)
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=80)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            return None

    def _run_forge_engine(
        self,
        engine: Any,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        seed: int,
        sampler: str,
        batch_size: int,
        plan: GenerationPlan,
        arch: str = "sdxl",
        moss_layout: Optional[List[dict]] = None,
        init_image_b64: Optional[str] = None,
        mask_image_b64: Optional[str] = None,
        denoising_strength: float = 0.75,
    ) -> List[Image.Image]:
        import math
        import numpy as np
        import torch
        from backend import memory_management
        from backend.sampling.sampling_function import sampling_cleanup, sampling_prepare
        from backend.xpu.block_manager import patch_model_for_block_offload
        from backend.xpu.tiled_diffusion import tiled_denoise_step

        moss_layout = moss_layout or []

        with torch.inference_mode():
            sig = inspect.signature(engine.get_learned_conditioning) if hasattr(engine, "get_learned_conditioning") else None
            if sig is not None and moss_layout and "layout_boxes" in sig.parameters:
                cond = engine.get_learned_conditioning([prompt] * batch_size, layout_boxes=moss_layout)
                uncond = engine.get_learned_conditioning([negative_prompt] * batch_size, layout_boxes=None)
            else:
                cond = engine.get_learned_conditioning([prompt] * batch_size)
                uncond = engine.get_learned_conditioning([negative_prompt] * batch_size)

            if plan.stage_isolation and engine.forge_objects.clip is not None:
                _evict_forge_stage(
                    getattr(engine.forge_objects.clip, "patcher", None),
                    getattr(engine.forge_objects.clip, "cond_stage_model", None),
                )

            # 2. Prepare denoiser & optional block offload
            unet = engine.forge_objects.unet
            if plan.block_offload and hasattr(unet, "model") and hasattr(unet.model, "diffusion_model"):
                patch_model_for_block_offload(unet.model.diffusion_model)

            device = memory_management.get_torch_device()
            latent_channels = getattr(engine.forge_objects.vae, "latent_channels", 4)
            downscale = getattr(engine.forge_objects.vae, "downscale_ratio", 8)
            lh, lw = max(1, height // downscale), max(1, width // downscale)

            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            noise = torch.randn((batch_size, latent_channels, lh, lw), generator=gen, dtype=torch.float32).to(device)

            orig_latents = None
            if init_image_b64:
                init_pil = _decode_b64_image(init_image_b64).resize((width, height), Image.Resampling.LANCZOS)
                arr = torch.from_numpy(np.array(init_pil).astype(np.float32) / 255.0).unsqueeze(0).to(device)
                prev_enc_tiled = memory_management.VAE_ALWAYS_TILED
                try:
                    if plan.tiled_vae != "off":
                        memory_management.VAE_ALWAYS_TILED = True
                    orig_latents = engine.encode_first_stage(arr.movedim(-1, 1) * 2.0 - 1.0).to(
                        device=device, dtype=torch.float32
                    )
                finally:
                    memory_management.VAE_ALWAYS_TILED = prev_enc_tiled
                    if plan.stage_isolation and engine.forge_objects.vae is not None:
                        _evict_forge_stage(
                            getattr(engine.forge_objects.vae, "patcher", None),
                            getattr(engine.forge_objects.vae, "first_stage_model", None),
                        )

            inpaint_mask = None
            if orig_latents is not None and mask_image_b64:
                mask_pil = _decode_b64_image(mask_image_b64).convert("L").resize((lw, lh), Image.Resampling.BILINEAR)
                m_arr = np.array(mask_pil).astype(np.float32) / 255.0
                inpaint_mask = torch.from_numpy(m_arr).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)

            k_model = unet.model
            flow_archs = {"flux_dev", "flux_schnell", "chroma", "z_image", "z_image_turbo", "moss_image", "sd35"}
            is_flow = (arch in flow_archs) or sampler.lower().startswith("flow")

            if is_flow:
                t_lin = torch.linspace(1.0, 0.0, steps + 1, device=device)
                img_seq = max(256, (lh // 2) * (lw // 2))
                mu = 0.5 + (1.15 - 0.5) * min(1.0, max(0.0, (img_seq - 256) / (4096 - 256)))
                shift = math.exp(mu)
                sigmas = (shift * t_lin) / (1.0 + (shift - 1.0) * t_lin)
                sigmas[-1] = 0.0
            elif hasattr(k_model, "predictor") and hasattr(k_model.predictor, "sigma"):
                sigma_min = float(getattr(k_model.predictor, "sigma_min", 0.0292))
                sigma_max = float(getattr(k_model.predictor, "sigma_max", 14.6146))
                rho = 7.0
                ramp = torch.linspace(0.0, 1.0, steps, device=device)
                k_sig = (sigma_max ** (1.0 / rho) + ramp * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))) ** rho
                sigmas = torch.cat([k_sig, torch.zeros((1,), device=device)])
            else:
                sigmas = torch.cat([torch.linspace(14.6146, 0.0292, steps, device=device), torch.zeros((1,), device=device)])

            if orig_latents is not None:
                start_idx = min(len(sigmas) - 2, max(0, int(steps * (1.0 - denoising_strength))))
                sigmas = sigmas[start_idx:]
                x = ((1.0 - sigmas[0]) * orig_latents + sigmas[0] * noise) if is_flow else (orig_latents + noise * sigmas[0])
            else:
                x = noise if is_flow else (noise * sigmas[0])

            # Pre-extract scalar sigmas once to avoid per-step GPU->CPU sync points.
            sigmas_cpu = sigmas.detach().cpu().tolist()
            sampling_prepare(unet, x)
            c_in, c_extra = _extract_kmodel_conds(cond, device=device)
            u_in, u_extra = _extract_kmodel_conds(uncond, device=device)
            prev_denoised = None
            sampler_low = sampler.lower()
            try:
                total_s = len(sigmas_cpu) - 1
                preview_interval = max(1, total_s // 8)
                for i in range(total_s):
                    if self.interrupt_event.is_set():
                        raise InterruptedError("Generation interrupted by user")
                    sigma = sigmas[i]
                    sigma_next = sigmas[i + 1]
                    sigma_val = float(sigmas_cpu[i])
                    sigma_next_val = float(sigmas_cpu[i + 1])

                    def _step_denoise(tile_x, _coords):
                        denoised_c = k_model.apply_model(tile_x, sigma.expand(tile_x.shape[0]), c_crossattn=c_in, **c_extra)
                        if cfg_scale != 1.0 and u_in is not None:
                            denoised_u = k_model.apply_model(tile_x, sigma.expand(tile_x.shape[0]), c_crossattn=u_in, **u_extra)
                            return denoised_u + cfg_scale * (denoised_c - denoised_u)
                        return denoised_c

                    if plan.tiled_diffusion:
                        tile_lat = max(32, ((plan.diffusion_tile_size // downscale) // 2) * 2)
                        tile_ov = max(8, ((tile_lat // 8) // 2) * 2)
                        denoised = tiled_denoise_step(x, _step_denoise, tile_latent_size=tile_lat, overlap=tile_ov)
                    else:
                        denoised = _step_denoise(x, (0, lh, 0, lw))

                    if is_flow:
                        d = (x - denoised) / sigma.clamp(min=1e-6)
                        x = x + d * (sigma_next - sigma)
                    elif "dpm" in sampler_low and sigma_next_val > 0.0 and prev_denoised is not None:
                        t_cur = -torch.log(sigma.clamp(min=1e-6))
                        t_next = -torch.log(sigma_next.clamp(min=1e-6))
                        t_prev = -torch.log(sigmas[i - 1].clamp(min=1e-6))
                        h = t_next - t_cur
                        r = (t_cur - t_prev) / h.clamp(min=1e-6)
                        d_comb = (1.0 + 1.0 / (2.0 * r)) * denoised - (1.0 / (2.0 * r)) * prev_denoised
                        x = (sigma_next / sigma.clamp(min=1e-6)) * x - torch.expm1(-h) * d_comb
                    else:
                        sigma_up = 0.0
                        sigma_down = sigma_next_val
                        if "euler a" in sampler_low and sigma_next_val > 0.0:
                            s_sq = max(1e-12, sigma_val * sigma_val)
                            sn_sq = sigma_next_val * sigma_next_val
                            sigma_up = math.sqrt((sn_sq * max(0.0, s_sq - sn_sq)) / s_sq)
                            sigma_down = math.sqrt(max(0.0, sn_sq - sigma_up * sigma_up))
                        d = (x - denoised) / sigma.clamp(min=1e-6)
                        x = x + d * (sigma_down - sigma_val)
                        if sigma_up > 0.0:
                            anc_noise = torch.randn(x.shape, generator=gen, dtype=x.dtype).to(device)
                            x = x + anc_noise * sigma_up
                    prev_denoised = denoised

                    if inpaint_mask is not None and orig_latents is not None:
                        if sigma_next_val > 0.0:
                            ref = ((1.0 - sigma_next) * orig_latents + sigma_next * noise) if is_flow else (orig_latents + noise * sigma_next)
                            x = inpaint_mask * x + (1.0 - inpaint_mask) * ref
                        else:
                            x = inpaint_mask * x + (1.0 - inpaint_mask) * orig_latents

                    self.broadcaster.emit(
                        "progress",
                        {"step": i + 1, "total_steps": total_s, "progress": round((i + 1) / max(1, total_s), 3)},
                    )
                    if self.broadcaster.has_listeners() and (i % preview_interval == 0 or i == total_s - 1):
                        preview_b64 = self._latent_to_preview_b64(denoised)
                        if preview_b64:
                            self.broadcaster.emit("preview", {"image_b64": preview_b64, "step": i + 1, "total_steps": total_s})
            finally:
                sampling_cleanup(unet)

            if plan.stage_isolation:
                _evict_forge_stage(unet, getattr(unet, "model", None))

            # 3. VAE Decode (single-pass tiled for big images / low VRAM)
            prev_tiled = memory_management.VAE_ALWAYS_TILED
            try:
                if plan.tiled_vae != "off":
                    memory_management.VAE_ALWAYS_TILED = True
                decoded = engine.decode_first_stage(x)
            finally:
                memory_management.VAE_ALWAYS_TILED = prev_tiled
                if plan.stage_isolation and engine.forge_objects.vae is not None:
                    _evict_forge_stage(
                        getattr(engine.forge_objects.vae, "patcher", None),
                        getattr(engine.forge_objects.vae, "first_stage_model", None),
                    )

            decoded = ((decoded.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0).round().to(torch.uint8).cpu()
        results: List[Image.Image] = []
        for b in range(decoded.shape[0]):
            arr = decoded[b].permute(1, 2, 0).numpy()
            results.append(Image.fromarray(arr))
        return results
