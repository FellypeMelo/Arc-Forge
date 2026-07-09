import torch
from backend.args import args


def stream_context():
    if torch.xpu.is_available():
        return torch.xpu.stream

    if torch.cuda.is_available():
        return torch.cuda.stream

    return None


def get_current_stream():
    try:
        if torch.xpu.is_available():
            device_id = torch.xpu.current_device()
            stream = torch.xpu.current_stream(device_id)
            # Dummy op to verify stream; synchronize so a broken stream raises
            # here (once, at startup) instead of surfacing later as an
            # unrelated-looking crash mid-generation on whatever call site
            # first waits on this stream's queued work.
            with torch.xpu.stream(stream):
                torch.zeros((1, 1), device=f"xpu:{device_id}")
            stream.synchronize()
            return stream
        if torch.cuda.is_available():
            device_id = torch.cuda.current_device()
            stream = torch.cuda.current_stream(device_id)
            with torch.cuda.stream(stream):
                torch.zeros((1, 1), device=f"cuda:{device_id}")
            stream.synchronize()
            return stream
    except Exception as e:
        print(f"[Arc-Forge] Warning: Could not initialize current stream: {e}")
        return None


def get_new_stream():
    try:
        if torch.xpu.is_available():
            device_id = torch.xpu.current_device()
            stream = torch.xpu.Stream(device_id)
            with torch.xpu.stream(stream):
                torch.zeros((1, 1), device=f"xpu:{device_id}")
            stream.synchronize()
            return stream
        if torch.cuda.is_available():
            device_id = torch.cuda.current_device()
            stream = torch.cuda.Stream(device_id)
            with torch.cuda.stream(stream):
                torch.zeros((1, 1), device=f"cuda:{device_id}")
            stream.synchronize()
            return stream
    except Exception as e:
        print(f"[Arc-Forge] Warning: Could not initialize new stream: {e}")
        return None


def should_use_stream():
    return stream_activated and current_stream is not None and mover_stream is not None


current_stream = get_current_stream()
mover_stream = get_new_stream()
stream_activated = args.cuda_stream

if stream_activated:
    if current_stream is None or mover_stream is None:
        print(f"[Arc-Forge] Stream requested but initialization failed. "
              f"current_stream={current_stream is not None}, "
              f"mover_stream={mover_stream is not None}")
