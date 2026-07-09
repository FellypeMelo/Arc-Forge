import os
import sys

# Mirrors modules_forge/initialization.py's own sys.path setup: backend/patcher/lora.py
# and backend/utils.py import vendored packages (gguf, lora collections) from here.
# Without this, `pytest` run directly can't even collect tests that import backend.*.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PACKAGES_3RDPARTY = os.path.join(_REPO_ROOT, 'packages_3rdparty')
if _PACKAGES_3RDPARTY not in sys.path:
    sys.path.insert(0, _PACKAGES_3RDPARTY)


def pytest_sessionfinish(session, exitstatus):
    """Backstop cleanup: remove a stray MagicMock/ dir if some test leaked one.

    The root cause (extensions.py doing os.makedirs on a mocked paths_internal)
    is fixed at the source; this keeps the working tree clean even if a new test
    introduces a similar leak.
    """
    import shutil
    stray = os.path.join(_REPO_ROOT, 'MagicMock')
    if os.path.isdir(stray):
        shutil.rmtree(stray, ignore_errors=True)
