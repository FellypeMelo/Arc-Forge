import os
import sys

# Mirrors modules_forge/initialization.py's own sys.path setup: backend/patcher/lora.py
# and backend/utils.py import vendored packages (gguf, lora collections) from here.
# Without this, `pytest` run directly can't even collect tests that import backend.*.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PACKAGES_3RDPARTY = os.path.join(_REPO_ROOT, 'packages_3rdparty')
if _PACKAGES_3RDPARTY not in sys.path:
    sys.path.insert(0, _PACKAGES_3RDPARTY)
