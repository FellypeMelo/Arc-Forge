"""
Unit tests for backend/operations_xpu.py FP8 Conv2d & Linear compute paths.
Regression guard for the Conv2d bias broadcast bug where 1D bias [C_out] used
to be added onto [N, C_out, H, W] along W instead of channel dimension C_out.
"""

import unittest
import torch

from backend import operations as ops
from backend.operations_xpu import ForgeOperationsXPU


class TestForgeOperationsXPU(unittest.TestCase):
    def test_fp8_conv2d_bias_broadcast_non_square_and_square(self):
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch.float8_e4m3fn not supported in this torch build")

        prev_dtype = ops.current_dtype
        ops.current_dtype = torch.float8_e4m3fn
        try:
            # Case 1: W != C_out (used to crash with RuntimeError)
            conv = ForgeOperationsXPU.Conv2d(3, 8, kernel_size=3, padding=1, bias=True)
            conv.parameters_manual_cast = True
            conv.weight.data = conv.weight.data.to(torch.float8_e4m3fn)
            conv.bias.data = torch.arange(8, dtype=torch.float16)

            x = torch.randn(2, 3, 12, 16, dtype=torch.float16)
            out = conv(x)
            self.assertEqual(out.shape, (2, 8, 12, 16))

            # Compare against standard FP16 conv with dequantized weights
            ref = torch.nn.functional.conv2d(
                x, conv.weight.data.to(torch.float16), conv.bias.data, padding=1
            )
            self.assertTrue(torch.allclose(out, ref, atol=1e-3))

            # Case 2: W == C_out (used to silently add bias along wrong dim!)
            conv2 = ForgeOperationsXPU.Conv2d(3, 8, kernel_size=3, padding=1, bias=True)
            conv2.parameters_manual_cast = True
            conv2.weight.data = conv2.weight.data.to(torch.float8_e4m3fn)
            conv2.bias.data = torch.arange(8, dtype=torch.float16) * 10.0

            x2 = torch.randn(1, 3, 6, 8, dtype=torch.float16)
            out2 = conv2(x2)
            ref2 = torch.nn.functional.conv2d(
                x2, conv2.weight.data.to(torch.float16), conv2.bias.data, padding=1
            )
            self.assertTrue(torch.allclose(out2, ref2, atol=1e-3))
        finally:
            ops.current_dtype = prev_dtype

    def test_fp8_linear_matches_dequantized_reference(self):
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch.float8_e4m3fn not supported in this torch build")

        prev_dtype = ops.current_dtype
        ops.current_dtype = torch.float8_e4m3fn
        try:
            lin = ForgeOperationsXPU.Linear(6, 4, bias=True)
            lin.parameters_manual_cast = True
            lin.weight = torch.nn.Parameter(torch.randn(4, 6, dtype=torch.float16).to(torch.float8_e4m3fn), requires_grad=False)
            lin.bias = torch.nn.Parameter(torch.ones(4, dtype=torch.float16), requires_grad=False)

            x = torch.randn(2, 5, 6, dtype=torch.float16)
            out = lin(x)
            ref = torch.nn.functional.linear(x, lin.weight.data.to(torch.float16), lin.bias.data)
            self.assertTrue(torch.allclose(out, ref, atol=1e-3))
        finally:
            ops.current_dtype = prev_dtype


if __name__ == "__main__":
    unittest.main()
