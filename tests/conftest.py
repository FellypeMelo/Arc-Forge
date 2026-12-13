import os
import sys

# Add packages_3rdparty to sys.path so backend/patcher/lora.py and backend/utils.py
# can import vendored packages (gguf, lora collections) during pytest runs.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PACKAGES_3RDPARTY = os.path.join(_REPO_ROOT, 'packages_3rdparty')
if _PACKAGES_3RDPARTY not in sys.path:
    sys.path.insert(0, _PACKAGES_3RDPARTY)


def pytest_sessionfinish(session, exitstatus):
    """Backstop cleanup: remove a stray MagicMock/ dir if some test leaked one."""
    import shutil
    stray = os.path.join(_REPO_ROOT, 'MagicMock')
    if os.path.isdir(stray):
        shutil.rmtree(stray, ignore_errors=True)
