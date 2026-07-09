import pytest
import torch
import torch.nn as nn

from backend.xpu.device import is_xpu_available
from backend.xpu.block_manager import patch_model_for_block_offload

pytestmark = pytest.mark.skipif(not is_xpu_available(), reason="requires a real XPU device")


class FakeUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_blocks = nn.ModuleList([nn.Linear(16, 16) for _ in range(4)])
        self.output_blocks = nn.ModuleList([nn.Linear(16, 16) for _ in range(4)])


def test_block_offload_moves_previous_block_to_cpu_and_pins_it():
    """
    Regression test: _ensure_block_on_device used to call pin_memory() on a
    parameter that was still XPU-resident (pin_memory only works on CPU
    tensors), raising RuntimeError on the *second* block activation. Moving
    to CPU must happen before pinning.
    """
    model = FakeUNet().to("xpu")
    patch_model_for_block_offload(model)

    x = torch.randn(2, 16, device="xpu")
    for block in model.input_blocks:
        x = block(x)  # must not raise

    # All but the last-activated block should have been offloaded back to
    # CPU and pinned, ready for a fast reload next time they're needed.
    for block in list(model.input_blocks)[:-1]:
        p = next(block.parameters())
        assert p.data.device.type == "cpu"
        assert p.data.is_pinned()

    # The most recently activated block stays resident on XPU.
    last_param = next(model.input_blocks[-1].parameters())
    assert last_param.data.device.type == "xpu"


def test_block_offload_output_stays_on_target_device():
    model = FakeUNet().to("xpu")
    patch_model_for_block_offload(model)

    x = torch.randn(2, 16, device="xpu")
    for block in model.input_blocks:
        x = block(x)

    assert x.device.type == "xpu"


def test_block_offload_reuses_the_same_pinned_buffer_across_cycles():
    """
    Regression test: _ensure_block_on_device used to call `.to(cpu)` then
    `pin_memory()` fresh on every single offload, paying a full page-locked
    allocation + copy every cycle instead of once. Run the block sequence
    twice and confirm the second cycle's offload reuses the exact same
    pinned tensor object (same storage) instead of allocating a new one.
    """
    model = FakeUNet().to("xpu")
    patch_model_for_block_offload(model)
    manager = model._xpu_block_manager

    x = torch.randn(2, 16, device="xpu")
    for block in model.input_blocks:
        x = block(x)

    offloaded_block = model.input_blocks[0]
    first_cycle_ptr = next(offloaded_block.parameters()).data.data_ptr()

    # Two more full passes -- re-activates block 0 (H2D reload) then
    # re-offloads it again each time. By the second pass, every block in the
    # sequence (including the one left resident at the end of the previous
    # pass) has been offloaded at least once, so staging entries are settled.
    for _ in range(2):
        x = torch.randn(2, 16, device="xpu")
        for block in model.input_blocks:
            x = block(x)

    staging_count_after_settling = len(manager._pinned_staging)

    x = torch.randn(2, 16, device="xpu")
    for block in model.input_blocks:
        x = block(x)

    second_cycle_ptr = next(offloaded_block.parameters()).data.data_ptr()

    assert first_cycle_ptr == second_cycle_ptr
    assert next(offloaded_block.parameters()).data.is_pinned()
    # No further growth once every block has been offloaded at least once --
    # proves re-offloading a block reuses its existing staging entries
    # instead of allocating new ones every cycle.
    assert len(manager._pinned_staging) == staging_count_after_settling
