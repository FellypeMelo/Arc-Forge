"""
Unit tests for the channels_last architecture-gating decision logic in
backend/xpu/config.py: is_validated_channels_last_guess() and
should_apply_channels_last().

These are pure functions of plain Python objects/classes -- no torch, no XPU
device, no real model graph -- so they're safe to exercise directly without
touching hardware.
"""

from backend.xpu import config


class SD15:
    """Stand-in for huggingface_guess's real SD15 estimated_config class.

    Named exactly `SD15` (not `_FakeSD15`) because the gating logic under
    test keys off `type(model_config).__mro__`'s class *names* -- it has to
    match the real huggingface_guess class name to be a meaningful test.
    """


class SD20:
    """Stand-in for huggingface_guess's real SD20 estimated_config class."""


class SD21UnclipL(SD15):
    """Subclasses of the validated families (e.g. SD21UnclipL/H,
    SD_X4Upscaler, SD15_instructpix2pix) should be picked up via MRO."""


class SDXL:
    """Stand-in for an SDXL estimated_config class -- NOT validated."""


class SD3:
    """Stand-in for an SD3 estimated_config class -- NOT validated."""


class Flux:
    """Stand-in for a Flux estimated_config class -- NOT validated."""


def test_validated_guess_names_are_sd1_and_sd2_only():
    assert config._CHANNELS_LAST_VALIDATED_GUESS_NAMES == {"SD15", "SD20"}


def test_is_validated_channels_last_guess_true_for_sd15_and_sd20():
    assert config.is_validated_channels_last_guess(SD15()) is True
    assert config.is_validated_channels_last_guess(SD20()) is True


def test_is_validated_channels_last_guess_true_for_sd1_sd2_subclass():
    # SD21UnclipL/H, SD_X4Upscaler, SD15_instructpix2pix etc. subclass SD15/SD20
    # in huggingface_guess -- an MRO-based check must still recognize them.
    assert config.is_validated_channels_last_guess(SD21UnclipL()) is True


def test_is_validated_channels_last_guess_false_for_sdxl_sd3_flux():
    assert config.is_validated_channels_last_guess(SDXL()) is False
    assert config.is_validated_channels_last_guess(SD3()) is False
    assert config.is_validated_channels_last_guess(Flux()) is False


def test_is_validated_channels_last_guess_false_for_none():
    # Missing/unknown config is treated as "not validated" -- safe default is
    # to skip, not to assume.
    assert config.is_validated_channels_last_guess(None) is False


def test_should_apply_channels_last_sd1_sd2_without_force():
    assert config.should_apply_channels_last(SD15(), force_all_architectures=False) is True
    assert config.should_apply_channels_last(SD20(), force_all_architectures=False) is True


def test_should_apply_channels_last_skips_unvalidated_without_force():
    assert config.should_apply_channels_last(SDXL(), force_all_architectures=False) is False
    assert config.should_apply_channels_last(SD3(), force_all_architectures=False) is False
    assert config.should_apply_channels_last(Flux(), force_all_architectures=False) is False
    assert config.should_apply_channels_last(None, force_all_architectures=False) is False


def test_should_apply_channels_last_force_all_architectures_overrides_gate():
    assert config.should_apply_channels_last(SDXL(), force_all_architectures=True) is True
    assert config.should_apply_channels_last(SD3(), force_all_architectures=True) is True
    assert config.should_apply_channels_last(Flux(), force_all_architectures=True) is True
    assert config.should_apply_channels_last(None, force_all_architectures=True) is True


def test_should_apply_channels_last_default_force_kwarg_is_false():
    # force_all_architectures defaults to False when omitted.
    assert config.should_apply_channels_last(SDXL()) is False
    assert config.should_apply_channels_last(SD15()) is True


def test_channels_last_force_all_architectures_toggle_defaults_disabled():
    try:
        assert config.is_channels_last_force_all_architectures() is False

        config.set_channels_last_force_all_architectures(True)
        assert config.is_channels_last_force_all_architectures() is True
    finally:
        config.set_channels_last_force_all_architectures(False)  # avoid leaking state
