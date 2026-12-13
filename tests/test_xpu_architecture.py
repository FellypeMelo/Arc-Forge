import torch.nn as nn

from backend.xpu.architecture import get_execution_blocks, get_high_resolution_blocks


class FakeUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Linear(1, 1)
        self.time_embed = nn.Linear(1, 1)
        self.input_blocks = nn.ModuleList([nn.Linear(1, 1) for _ in range(6)])
        self.middle_block = nn.Linear(1, 1)
        self.output_blocks = nn.ModuleList([nn.Linear(1, 1) for _ in range(6)])
        self.out = nn.Linear(1, 1)


class FakeMMDiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.x_embedder = nn.Linear(1, 1)
        self.context_embedder = nn.Linear(1, 1)
        self.joint_blocks = nn.ModuleList([nn.Linear(1, 1) for _ in range(4)])
        self.final_layer = nn.Linear(1, 1)


class FakeGenericModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(1, 1)
        self.b = nn.Linear(1, 1)


def test_unet_execution_blocks_include_entry_middle_and_exit():
    model = FakeUNet()
    blocks = get_execution_blocks(model)
    # conv_in + time_embed + 6 input + middle_block + 6 output + out
    assert len(blocks) == 2 + 6 + 1 + 6 + 1
    assert blocks[0] is model.conv_in
    assert blocks[1] is model.time_embed
    assert blocks[-1] is model.out


def test_mmdit_execution_blocks_include_embedders_and_joint_blocks():
    model = FakeMMDiT()
    blocks = get_execution_blocks(model)
    assert len(blocks) == 2 + 4 + 1
    assert blocks[0] is model.x_embedder
    assert blocks[-1] is model.final_layer


def test_generic_model_falls_back_to_children():
    model = FakeGenericModel()
    blocks = get_execution_blocks(model)
    assert list(blocks) == list(model.children())


def test_unet_and_block_manager_agree_on_block_count_via_shared_registry():
    # Regression guard for the DRY fix: block_manager.py must resolve blocks
    # through this single module, not its own copy.
    from backend.xpu import block_manager

    assert block_manager.get_execution_blocks is get_execution_blocks


def test_high_resolution_blocks_named_for_unet():
    model = FakeUNet()
    blocks = get_high_resolution_blocks(model, count=4)
    names = [name for name, _ in blocks]
    assert names == ["input_0", "input_1", "input_2", "input_3", "output_2", "output_3", "output_4", "output_5"]


def test_high_resolution_blocks_empty_for_mmdit():
    # DeepCache has no defined high-res boundary for joint_blocks architectures yet.
    model = FakeMMDiT()
    assert get_high_resolution_blocks(model, count=4) == []


def test_high_resolution_blocks_empty_for_generic_model():
    model = FakeGenericModel()
    assert get_high_resolution_blocks(model, count=4) == []


def test_flux_and_single_stream_dit_block_detection():
    from backend.xpu.architecture import detect_model_family

    class FakeFlux(nn.Module):
        def __init__(self):
            super().__init__()
            self.img_in = nn.Linear(1, 1)
            self.txt_in = nn.Linear(1, 1)
            self.double_blocks = nn.ModuleList([nn.Linear(1, 1) for _ in range(2)])
            self.single_blocks = nn.ModuleList([nn.Linear(1, 1) for _ in range(3)])
            self.final_layer = nn.Linear(1, 1)

    class FakeDiT(nn.Module):
        def __init__(self):
            super().__init__()
            self.x_embedder = nn.Linear(1, 1)
            self.layers = nn.ModuleList([nn.Linear(1, 1) for _ in range(4)])
            self.final_layer = nn.Linear(1, 1)

    flux = FakeFlux()
    assert detect_model_family(flux) == "flux"
    assert len(get_execution_blocks(flux)) == 2 + 2 + 3 + 1

    dit = FakeDiT()
    assert detect_model_family(dit) == "dit"
    assert len(get_execution_blocks(dit)) == 1 + 4 + 1
