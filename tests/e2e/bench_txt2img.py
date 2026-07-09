#!/usr/bin/env python3
"""Headless txt2img generation benchmark for Arc-Forge (Intel Arc / PyTorch XPU).

Standalone client. It drives a running Arc-Forge API server
(launched with ``--api --nowebui``, default port 7861) over REST and measures
sustained iterations-per-second for a txt2img scenario.

Methodology
-----------
* Fixed prompt / sampler / cfg / seed / batch so runs are comparable.
* ``--warmup`` runs are executed and their timings discarded. The first
  generation absorbs checkpoint load, XPU kernel JIT / channels_last warmup
  and (optionally) OpenVINO / torch.compile graph build; measuring it would
  poison the number.
* ``--repeats`` timed runs follow. Per run: ``it/s = steps / gen_time_s``
  (wall-clock around the POST). We report the MEDIAN it/s across repeats
  (median is robust to a single scheduler / thermal outlier).
* VRAM peak is best-effort via ``GET /sdapi/v1/memory`` (see ``query_vram_peak``).
* Optional cross-check: parse the it/s that Forge itself prints (tqdm) from a
  captured server log via ``--forge-log``.

Output JSON schema::

    {
      "gpu": "<device name>",
      "scenarios": [
        {
          "name": "512x512x20",
          "width": 512, "height": 512, "steps": 20,
          "sampler": "Euler a",
          "its": 5.1,               # median client-measured it/s
          "gen_time_s": 3.92,       # median wall-clock per run
          "vram_peak_mb": 6234.0,   # or null if unavailable on this backend
          "repeats": 3,
          "source": "client-wallclock",
          "forge_stdout_its": 6.4   # only present if --forge-log parsed a value
        }
      ]
    }

This module does NOT launch the server and does NOT require an XPU to import.
Run ``python -m tests.e2e.bench_txt2img --help`` (or execute the file directly)
for usage. See ``docs/e2e-bench.md`` for the exact launch + run commands.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from typing import Any, Optional

import requests

# ---------------------------------------------------------------------------
# Defaults (owner acceptance scenario: SD1.5 512x512 / 20 steps).
# ---------------------------------------------------------------------------
DEFAULT_API_URL = "http://127.0.0.1:7861"
DEFAULT_PROMPT = "a photo of a cat, highly detailed"
DEFAULT_NEGATIVE = ""
DEFAULT_SAMPLER = "Euler a"
DEFAULT_CFG = 7.0
DEFAULT_SEED = 12345
DEFAULT_STEPS = 20
DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512
DEFAULT_REPEATS = 3
DEFAULT_WARMUP = 1
# One txt2img request timeout. First (warmup) call includes model load; be generous.
DEFAULT_TIMEOUT = 600.0

# tqdm progress lines look like "100%|####| 20/20 [00:03<00:00,  5.12it/s]" or
# "... 1.23s/it]". Capture both forms.
_ITS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*it/s")
_SIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*s/it")


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def wait_for_api(session: requests.Session, api_url: str, timeout_s: float = 300.0,
                 poll_s: float = 2.0) -> bool:
    """Block until the API answers a cheap GET, or timeout. Returns readiness."""
    deadline = time.time() + timeout_s
    probe = api_url.rstrip("/") + "/sdapi/v1/samplers"
    while time.time() < deadline:
        try:
            r = session.get(probe, timeout=10)
            if r.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(poll_s)
    return False


def build_payload(prompt: str, negative: str, sampler: str, steps: int, cfg: float,
                  width: int, height: int, seed: int, send_images: bool) -> dict:
    """Deterministic single-image txt2img request body."""
    return {
        "prompt": prompt,
        "negative_prompt": negative,
        "sampler_name": sampler,
        "scheduler": "Automatic",
        "steps": steps,
        "cfg_scale": cfg,
        "width": width,
        "height": height,
        "batch_size": 1,
        "n_iter": 1,
        "seed": seed,
        "subseed": -1,
        "seed_resize_from_h": -1,
        "seed_resize_from_w": -1,
        "restore_faces": False,
        "tiling": False,
        "send_images": send_images,
        "save_images": False,
    }


def post_txt2img(session: requests.Session, api_url: str, payload: dict,
                 timeout: float) -> tuple[dict[str, Any], float]:
    """POST one txt2img request. Returns (response_json, wall_clock_seconds).

    Wall clock is measured tightly around the request so it/s reflects the full
    server-side generation (sampling + VAE decode + encode of the response).
    """
    endpoint = api_url.rstrip("/") + "/sdapi/v1/txt2img"
    t0 = time.perf_counter()
    resp = session.post(endpoint, json=payload, timeout=timeout)
    elapsed = time.perf_counter() - t0
    resp.raise_for_status()
    return resp.json(), elapsed


# ---------------------------------------------------------------------------
# VRAM
# ---------------------------------------------------------------------------
def query_vram_peak(session: requests.Session, api_url: str) -> Optional[float]:
    """Best-effort VRAM peak (MB) from ``GET /sdapi/v1/memory``.

    The stock Arc-Forge memory route reports peaks only under a ``cuda`` key and
    only when ``torch.cuda.is_available()`` is true. On a native torch-XPU build
    that branch is False, so this returns None on Arc unless the server exposes
    an XPU-aware memory payload (an ``xpu`` key or populated ``cuda`` peaks).

    We defensively parse three shapes:
      * cuda.allocated.peak / cuda.reserved.peak (A1111/CUDA)
      * xpu.allocated.peak / xpu.reserved.peak   (hypothetical XPU extension)
      * xpu.reserved_mb / xpu.active_mb          (backend.xpu.memory stats shape)

    For the true per-generation peak on XPU without such a route, use the
    co-located auxiliary probe ``tests/e2e/xpu_mem_probe.py`` (torch.xpu
    max-allocated) — see ``docs/e2e-bench.md``.
    """
    endpoint = api_url.rstrip("/") + "/sdapi/v1/memory"
    try:
        r = session.get(endpoint, timeout=15)
        r.raise_for_status()
        data = r.json()
    except (requests.RequestException, ValueError):
        return None

    def _peak_bytes(section: Any) -> Optional[float]:
        if not isinstance(section, dict):
            return None
        for key in ("allocated", "reserved", "active"):
            sub = section.get(key)
            if isinstance(sub, dict) and isinstance(sub.get("peak"), (int, float)):
                return float(sub["peak"])
        return None

    for name in ("cuda", "xpu"):
        peak = _peak_bytes(data.get(name))
        if peak is not None:
            return round(peak / (1024 ** 2), 1)

    # backend.xpu.memory stats shape (already MB, no true peak — approximate).
    xpu = data.get("xpu")
    if isinstance(xpu, dict):
        for key in ("reserved_mb", "active_mb"):
            if isinstance(xpu.get(key), (int, float)):
                return round(float(xpu[key]), 1)
    return None


def query_gpu_name(session: requests.Session, api_url: str,
                   fallback: str = "unknown") -> str:
    """Best-effort device name. Tries /internal/sysinfo, then falls back."""
    endpoint = api_url.rstrip("/") + "/internal/sysinfo"
    try:
        r = session.get(endpoint, timeout=15)
        if r.status_code == 200:
            info = r.json()
            # sysinfo nests GPU under "Torch env info" as free text; scan for Arc.
            blob = json.dumps(info)
            m = re.search(r"(Intel\(R\)?\s*Arc[^\"\\,]*)", blob)
            if m:
                return m.group(1).strip()
    except (requests.RequestException, ValueError):
        pass
    return fallback


# ---------------------------------------------------------------------------
# stdout cross-check
# ---------------------------------------------------------------------------
def parse_forge_its_from_log(path: str) -> Optional[float]:
    """Parse the last it/s Forge printed (tqdm) from a captured server log.

    Handles both ``N.NNit/s`` and ``N.NNs/it`` (inverted). Returns the median of
    all parsed values, or None if the file is missing / has no timing lines.
    """
    values: list[float] = []
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                m = _ITS_RE.search(line)
                if m:
                    values.append(float(m.group(1)))
                    continue
                m = _SIT_RE.search(line)
                if m:
                    sit = float(m.group(1))
                    if sit > 0:
                        values.append(1.0 / sit)
    except OSError:
        return None
    if not values:
        return None
    return round(statistics.median(values), 3)


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------
def run_scenario(session: requests.Session, api_url: str, name: str, prompt: str,
                 negative: str, sampler: str, steps: int, cfg: float, width: int,
                 height: int, seed: int, repeats: int, warmup: int, timeout: float,
                 send_images: bool, forge_log: Optional[str] = None,
                 verbose: bool = True) -> dict[str, Any]:
    """Run warmup + timed repeats, return one scenario result dict."""
    payload = build_payload(prompt, negative, sampler, steps, cfg, width, height,
                            seed, send_images)

    for i in range(warmup):
        if verbose:
            print(f"[{name}] warmup {i + 1}/{warmup} (discarded)...", flush=True)
        _, elapsed = post_txt2img(session, api_url, payload, timeout)
        if verbose:
            print(f"[{name}]   warmup took {elapsed:.2f}s", flush=True)

    its_samples: list[float] = []
    time_samples: list[float] = []
    for i in range(repeats):
        resp, elapsed = post_txt2img(session, api_url, payload, timeout)
        if not resp.get("images"):
            # send_images may be False; only treat as error if server flagged one.
            if send_images:
                raise RuntimeError(f"[{name}] server returned no image on run {i + 1}")
        its = steps / elapsed if elapsed > 0 else 0.0
        its_samples.append(its)
        time_samples.append(elapsed)
        if verbose:
            print(f"[{name}] run {i + 1}/{repeats}: {elapsed:.2f}s -> "
                  f"{its:.2f} it/s", flush=True)

    median_its = round(statistics.median(its_samples), 3)
    median_time = round(statistics.median(time_samples), 3)
    vram_peak = query_vram_peak(session, api_url)

    result: dict[str, Any] = {
        "name": name,
        "width": width,
        "height": height,
        "steps": steps,
        "sampler": sampler,
        "its": median_its,
        "gen_time_s": median_time,
        "vram_peak_mb": vram_peak,
        "repeats": repeats,
        "source": "client-wallclock",
    }

    if forge_log:
        forge_its = parse_forge_its_from_log(forge_log)
        if forge_its is not None:
            result["forge_stdout_its"] = forge_its
            if verbose:
                print(f"[{name}] cross-check (Forge stdout): {forge_its} it/s "
                      f"vs client {median_its} it/s", flush=True)

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Headless txt2img it/s benchmark for Arc-Forge (Intel Arc XPU).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--api-url", default=DEFAULT_API_URL,
                   help="Base URL of the running Arc-Forge API server.")
    p.add_argument("--name", default=None,
                   help="Scenario name (default: WxHxSTEPS).")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--negative", default=DEFAULT_NEGATIVE)
    p.add_argument("--sampler", default=DEFAULT_SAMPLER)
    p.add_argument("--cfg", type=float, default=DEFAULT_CFG)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    p.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    p.add_argument("--repeats", type=int, default=DEFAULT_REPEATS,
                   help="Timed runs (median reported).")
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP,
                   help="Discarded warmup runs (absorb load + compile).")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                   help="Per-request timeout in seconds.")
    p.add_argument("--gpu", default=None,
                   help="Override device name in output (else auto-detect).")
    p.add_argument("--forge-log", default=None,
                   help="Path to a captured server log to cross-check it/s.")
    p.add_argument("--send-images", dest="send_images", action="store_true",
                   default=True, help="Return base64 image (default).")
    p.add_argument("--no-send-images", dest="send_images", action="store_false",
                   help="Skip base64 image transfer (leaner timing).")
    p.add_argument("--wait", type=float, default=0.0,
                   help="Seconds to wait for the API to come up before benching.")
    p.add_argument("--out", default=None,
                   help="Write JSON result to this path (else stdout only).")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    name = args.name or f"{args.width}x{args.height}x{args.steps}"

    session = requests.Session()

    if args.wait > 0:
        print(f"Waiting up to {args.wait:.0f}s for API at {args.api_url}...",
              flush=True)
        if not wait_for_api(session, args.api_url, timeout_s=args.wait):
            print(f"ERROR: API at {args.api_url} not ready after {args.wait:.0f}s",
                  file=sys.stderr)
            return 2

    gpu = args.gpu or query_gpu_name(session, args.api_url)

    scenario = run_scenario(
        session, args.api_url, name=name, prompt=args.prompt,
        negative=args.negative, sampler=args.sampler, steps=args.steps,
        cfg=args.cfg, width=args.width, height=args.height, seed=args.seed,
        repeats=args.repeats, warmup=args.warmup, timeout=args.timeout,
        send_images=args.send_images, forge_log=args.forge_log,
    )

    report = {"gpu": gpu, "scenarios": [scenario]}
    text = json.dumps(report, indent=2)
    print(text, flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"\nWrote {args.out}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
