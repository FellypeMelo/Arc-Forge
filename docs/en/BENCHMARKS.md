🇬🇧 English | [🇧🇷 Português](../pt-BR/BENCHMARKS.md)

# BENCHMARKS

Performance log. Fill in on every relevant change to backend/xpu, attention, memory, or OpenVINO.

## Rules

- Always 2 runs: warm-up + measurement. Report the measurement run.
- Same seed, same prompt, same sampler across comparisons.
- Peak VRAM via `torch.xpu.max_memory_allocated()` (reset before the run).
- A regression >5% in it/s or peak VRAM blocks the merge (see [TESTING.md](TESTING.md)).

## Schema

| Field | Description | Example |
|---|---|---|
| gpu | GPU model | Arc B580 |
| driver | Intel driver version | 32.0.101.6xxx |
| model | Checkpoint + architecture | perfectdeliberate_v50A (SD1.5) |
| resolution | WxH | 512x512 |
| steps | Sampling steps | 20 |
| it/s | Iterations per second (warm run) | 5.06 |
| peak_vram | Peak VRAM in MB | 4200 |
| date | YYYY-MM-DD | 2026-07-09 |
| commit | Short hash | 57ef214 |
| flags | Relevant config (channels_last, attention, OV, dtype) | NHWC on, chunked attn, FP16 |

## Results

| gpu | driver | model | resolution | steps | it/s | peak_vram (MB) | date | commit | flags |
|---|---|---|---|---|---|---|---|---|---|
| _(empty — to be filled in)_ | | | | | | | | | |

## Known baseline (informal, not reproduced here)

- Arc B580, SD1.5 512x512/20 steps: warm generation 6.84s -> 3.95s with channels_last (1.73x), measured on real hardware (see the comment in `backend/xpu/config.py`). To be formalized in the table above during the next benchmarking session.
