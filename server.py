"""
Arc-Forge Headless XPU Server Entry Point
=========================================
Sets SYCL / oneDNN kernel cache tuning BEFORE importing torch, mounts
packages_3rdparty, and runs the FastAPI XPU worker.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

# Must be set before torch is imported so SYCL/oneDNN persist compiled kernels.
os.environ.setdefault("ONEDNN_PRIMITIVE_CACHE_CAPACITY", "1024")
os.environ.setdefault("SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMAND_LISTS", "1")
os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")
os.environ.setdefault("ZE_DEBUG", "0")
if sys.platform == "win32" and not os.environ.get("CC") and not any(shutil.which(c) for c in ("cl", "gcc", "clang")):
    os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_PACKAGES_3RDPARTY = os.path.join(_REPO_ROOT, "packages_3rdparty")
if _PACKAGES_3RDPARTY not in sys.path:
    sys.path.insert(0, _PACKAGES_3RDPARTY)


def _load_dotenv(env_path: str) -> None:
    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                k = k.strip()
                if k.startswith("export "):
                    k = k[7:].strip()
                v = v.strip()
                if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
                    v = v[1:-1]
                if k and k not in os.environ:
                    os.environ[k] = v
    except Exception:
        pass


_load_dotenv(os.path.join(_REPO_ROOT, ".env"))

import uvicorn
from backend.server.app import create_app


def main():
    parser = argparse.ArgumentParser(description="Arc-Forge Headless XPU Worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--outputs-dir", default=None)
    args, _ = parser.parse_known_args()

    if args.models_dir:
        os.environ["ARC_FORGE_MODELS_DIR"] = args.models_dir
    if args.outputs_dir:
        os.environ["ARC_FORGE_OUTPUTS_DIR"] = args.outputs_dir

    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
