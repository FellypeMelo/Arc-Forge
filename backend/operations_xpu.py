import torch
from backend import operations as ops


def _is_fp8_dtype(dtype) -> bool:
    if hasattr(torch, "float8_e4m3fn") and dtype == torch.float8_e4m3fn:
        return True
    if hasattr(torch, "float8_e5m2") and dtype == torch.float8_e5m2:
        return True
    return False


def _prepare_fp8_compute_weights(layer, x, target_dtype):
    """
    Retrieve weight/bias via manual cast and dequantize FP8 weights to input
    compute dtype (typically FP16) while keeping weights stored in FP8.
    """
    weight, bias, signal = ops.weights_manual_cast(
        layer, x, skip_weight_dtype=True, skip_bias_dtype=True
    )
    return weight, bias, signal


def _dequantize_for_compute(tensor, compute_dtype):
    if tensor is None:
        return None
    if tensor.dtype != compute_dtype:
        return tensor.to(dtype=compute_dtype)
    return tensor


def enable_channels_last_if_xpu(module) -> bool:
    """Convert module parameters to channels_last (NHWC) for Intel oneDNN XPU."""
    if module is None:
        return False
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            module.to(memory_format=torch.channels_last)
            return True
    except Exception:
        pass
    return False


class ForgeOperationsXPU(ops.ForgeOperations):
    class Linear(ops.ForgeOperations.Linear):
        def forward(self, x):
            if self.parameters_manual_cast:
                target_dtype = ops.current_dtype
                if _is_fp8_dtype(target_dtype):
                    # FP8 storage, FP16 compute avoids slow input FP16->FP8 cast on Arc.
                    weight, bias, signal = _prepare_fp8_compute_weights(self, x, target_dtype)
                    with ops.main_stream_worker(weight, bias, signal):
                        w_compute = _dequantize_for_compute(weight, x.dtype)
                        b_compute = _dequantize_for_compute(bias, x.dtype)
                        return torch.nn.functional.linear(x, w_compute, b_compute)

            return super().forward(x)

    class Conv2d(ops.ForgeOperations.Conv2d):
        def forward(self, x):
            is_xpu_4d = x.ndim == 4 and x.device.type == "xpu"
            if self.parameters_manual_cast:
                target_dtype = ops.current_dtype
                if _is_fp8_dtype(target_dtype):
                    weight, bias, signal = _prepare_fp8_compute_weights(self, x, target_dtype)
                    with ops.main_stream_worker(weight, bias, signal):
                        w_compute = _dequantize_for_compute(weight, x.dtype)
                        b_compute = _dequantize_for_compute(bias, x.dtype)
                        if is_xpu_4d:
                            x = x.to(memory_format=torch.channels_last)
                            if w_compute is not None and w_compute.ndim == 4:
                                w_compute = w_compute.to(memory_format=torch.channels_last)
                        return self._conv_forward(x, w_compute, b_compute)

            if is_xpu_4d and self.weight.is_contiguous(memory_format=torch.channels_last):
                x = x.to(memory_format=torch.channels_last)
            return super().forward(x)
