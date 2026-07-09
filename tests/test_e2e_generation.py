"""End-to-end generation acceptance test for Arc-Forge (Intel Arc / XPU).

TDD encoding of the owner's acceptance criterion: on real Arc hardware, SD1.5
512x512 / 20 steps must sustain **it/s >= 4.0** (target 5.0). The threshold lives
here so a regression below it fails CI once run on the box.

This test is heavy and hardware-bound, so it is:
  * marked ``@pytest.mark.e2e`` (deselected by default via ``-m "not e2e"``), and
  * skipped unless BOTH a usable XPU device AND the SD1.5 checkpoint are present.

It launches a headless API server (``launch.py --api --nowebui``, port 7861),
waits for readiness, runs one warmup + repeats through the shared bench harness
(``tests/e2e/bench_txt2img.py``), then asserts the median it/s.

Run it explicitly on the Arc box::

    venv/Scripts/python.exe -m pytest tests/test_e2e_generation.py -m e2e -s
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import time

import pytest

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CKPT = os.path.join(_REPO_ROOT, "models", "Stable-diffusion",
                     "perfectdeliberate_v50A.safetensors")
_VENV_PY = os.path.join(_REPO_ROOT, "venv", "Scripts", "python.exe")
_LAUNCH = os.path.join(_REPO_ROOT, "launch.py")

_API_PORT = 7861
_API_URL = f"http://127.0.0.1:{_API_PORT}"

# XPU command-line args mirrored from webui-user.bat, plus headless API flags.
_XPU_ARGS = ["--skip-torch-cuda-test", "--pin-shared-memory", "--cuda-stream"]

# Acceptance threshold (owner criterion): must clear 4.0 it/s, target 5.0.
_ITS_ACCEPT = 4.0
_ITS_TARGET = 5.0

_STARTUP_TIMEOUT_S = 900.0  # first boot loads torch-XPU + checkpoint; be generous.


# ---------------------------------------------------------------------------
# Skip gating
# ---------------------------------------------------------------------------
def _xpu_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    return hasattr(torch, "xpu") and torch.xpu.is_available()


_SKIP_REASON = None
if not _xpu_available():
    _SKIP_REASON = "no usable XPU device (Intel Arc) available"
elif not os.path.isfile(_CKPT):
    _SKIP_REASON = f"SD1.5 checkpoint not found: {_CKPT}"

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or ""),
]


# ---------------------------------------------------------------------------
# Load the bench harness from its file (avoids package-path assumptions).
# ---------------------------------------------------------------------------
def _load_bench_module():
    bench_path = os.path.join(_REPO_ROOT, "tests", "e2e", "bench_txt2img.py")
    spec = importlib.util.spec_from_file_location("arcforge_bench_txt2img",
                                                  bench_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------
def _terminate(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        import psutil
        parent = psutil.Process(proc.pid)
        for child in parent.children(recursive=True):
            child.terminate()
        parent.terminate()
        _, alive = psutil.wait_procs([parent], timeout=15)
        for p in alive:
            p.kill()
    except Exception:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


@pytest.fixture(scope="module")
def api_server():
    """Launch the headless Arc-Forge API, yield (bench_module, log_path)."""
    bench = _load_bench_module()

    log_fd, log_path = tempfile.mkstemp(prefix="arcforge_api_", suffix=".log")
    log_file = os.fdopen(log_fd, "w", encoding="utf-8", errors="ignore")

    cmd = [
        _VENV_PY, _LAUNCH,
        "--api", "--nowebui",
        "--port", str(_API_PORT),
        "--ckpt", _CKPT,
        "--skip-install",
        *_XPU_ARGS,
    ]

    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]

    proc = subprocess.Popen(
        cmd, cwd=_REPO_ROOT, stdout=log_file, stderr=subprocess.STDOUT,
        creationflags=creationflags,
    )

    import requests
    session = requests.Session()
    try:
        ready = bench.wait_for_api(session, _API_URL,
                                   timeout_s=_STARTUP_TIMEOUT_S, poll_s=3.0)
        if not ready:
            _terminate(proc)
            log_file.flush()
            pytest.fail(f"API did not become ready within {_STARTUP_TIMEOUT_S:.0f}s; "
                        f"see server log: {log_path}")
        # Give the model-at-start load a moment to settle after the socket opens.
        time.sleep(2.0)
        yield bench, log_path
    finally:
        _terminate(proc)
        try:
            log_file.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# The acceptance test
# ---------------------------------------------------------------------------
def test_sd15_512_20steps_meets_its_threshold(api_server):
    bench, log_path = api_server
    import requests
    session = requests.Session()

    scenario = bench.run_scenario(
        session, _API_URL,
        name="512x512x20",
        prompt=bench.DEFAULT_PROMPT,
        negative=bench.DEFAULT_NEGATIVE,
        sampler=bench.DEFAULT_SAMPLER,
        steps=20, cfg=bench.DEFAULT_CFG,
        width=512, height=512, seed=bench.DEFAULT_SEED,
        repeats=3, warmup=1, timeout=bench.DEFAULT_TIMEOUT,
        send_images=True, forge_log=log_path,
    )

    its = scenario["its"]
    print(f"\nSD1.5 512x512/20 -> {its} it/s "
          f"(accept >= {_ITS_ACCEPT}, target {_ITS_TARGET}); "
          f"gen_time {scenario['gen_time_s']}s, "
          f"vram_peak {scenario['vram_peak_mb']} MB, "
          f"forge_stdout {scenario.get('forge_stdout_its')}")

    assert its >= _ITS_ACCEPT, (
        f"SD1.5 512x512/20 it/s regressed: {its} < accept threshold "
        f"{_ITS_ACCEPT} (owner target {_ITS_TARGET})"
    )
