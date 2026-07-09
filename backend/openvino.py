"""OpenVINO inference path for Arc-Forge (opt-in, off by default).

Design (see docs/DECISIONS.md ADR-009 / ADR-012):
  OpenVINO accelerates the *UNet only*. The text encoder(s) and VAE stay on the
  torch/XPU path. Rationale:
    * ClassicTextProcessingEngine drives the CLIP transformer directly in torch
      (per-layer hidden states for clip-skip, textual-inversion token embedding
      replacement, final_layer_norm, text_projection). A compiled OV text encoder
      is an opaque graph that cannot satisfy that contract -> it used to crash at
      classic_engine.py:85 (`text_encoder.transformer...`). Keeping CLIP in torch
      removes that crash and preserves all prompt features.
    * The Forge VAE patcher wraps a rich IntegratedAutoencoderKL (process_in/out,
      tiled decode, Arc OOM-recovery ladder). Replacing it with a bare OV wrapper
      breaks that contract. The torch VAE already runs well on Arc.
  The UNet is ~95% of diffusion compute, so UNet-only OV captures the benefit
  while staying compatible with the rest of the Forge pipeline.

Limitations:
  * LoRA / ControlNet do not cross the compiled UNet. ControlNet now raises an
    explicit error instead of silently being ignored.
  * SDXL `y` reaching the UNet is already the Fourier-embedded conditioning
    vector; raw `time_ids` are reconstructed from the latent spatial size
    (correct for standard txt2img/img2img; original!=target size is a documented
    edge case).
"""

import os
import torch
import logging

from modules import shared, paths

logger = logging.getLogger(__name__)

OPENVINO_AVAILABLE = False
try:
    import openvino  # noqa: F401
    from optimum.intel import OVStableDiffusionPipeline, OVStableDiffusionXLPipeline
    OPENVINO_AVAILABLE = True
except ImportError:
    pass


# SDXL diffusers/OV UNet consumes added conditioning as text_embeds(1280) + time_ids(6).
SDXL_TEXT_EMBED_DIM = 1280
# SDXL latent -> pixel scale factor (VAE downsamples by 8).
SDXL_VAE_SCALE_FACTOR = 8


def is_enabled():
    if not OPENVINO_AVAILABLE:
        return False
    return getattr(shared.opts, 'openvino_enable', False)


def int8_enabled():
    """INT8 (NNCF) weight compression of the OV UNet, opt-in. See ADR-012."""
    if not OPENVINO_AVAILABLE:
        return False
    return getattr(shared.opts, 'openvino_int8', False)


def int4_enabled():
    """INT4 (NNCF) weight compression of the OV UNet, opt-in. See ADR-015.

    Takes precedence over INT8: quarters the UNet weight footprint vs FP16 at the
    cost of extra dequant work (and coarser weights). A separate cached IR.
    """
    if not OPENVINO_AVAILABLE:
        return False
    return getattr(shared.opts, 'openvino_int4', False)


def get_cache_dir(model_hash, int8=False, int4=False):
    if int4:
        suffix = f"{model_hash}_int4"
    elif int8:
        suffix = f"{model_hash}_int8"
    else:
        suffix = model_hash
    d = os.path.join(paths.models_path, "OpenVINO", suffix)
    os.makedirs(d, exist_ok=True)
    return d


def _compiled_cache_dir(ir_dir):
    """Directory where the OV runtime persists *compiled* kernels (ov::cache_dir).

    Without this OpenVINO only caches the exported IR and recompiles kernels on
    every load; pointing CACHE_DIR here persists the compiled blobs.
    """
    d = os.path.join(ir_dir, "ov_compiled_cache")
    os.makedirs(d, exist_ok=True)
    return d


def _ov_load_config(ir_dir):
    return {"CACHE_DIR": _compiled_cache_dir(ir_dir)}


class OpenVINOUNetWrapper(torch.nn.Module):
    """Torch-facing UNet that delegates the forward pass to an OpenVINO runtime.

    Presents the attribute surface KModel / UnetPatcher / memory_management expect
    (storage/computation dtype, *_device) while holding no real torch parameters
    (weights live in the OV compiled model).
    """

    def __init__(self, ov_unet, config, is_sdxl=None, vae_scale_factor=SDXL_VAE_SCALE_FACTOR):
        super().__init__()
        self.ov_unet = ov_unet
        self.config = config

        # Forge memory-management / KModel contract.
        self.dtype = torch.float32
        self.storage_dtype = torch.float32
        self.computation_dtype = torch.float32
        self.device = torch.device("cpu")
        self.load_device = torch.device("cpu")
        self.offload_device = torch.device("cpu")
        self.initial_device = torch.device("cpu")

        if is_sdxl is None:
            try:
                is_sdxl = config.get("addition_embed_type", None) == "text_time"
            except AttributeError:
                is_sdxl = False
        self.is_sdxl = is_sdxl
        self.vae_scale_factor = vae_scale_factor

    def _build_time_ids(self, x, dtype):
        """Reconstruct raw SDXL time_ids from the latent spatial size.

        Order matches backend/diffusion_engine/sdxl.py:
            [orig_h, orig_w, crop_top, crop_left, target_h, target_w]
        For standard txt2img/img2img orig == target == actual pixel size.
        """
        h = int(x.shape[-2]) * self.vae_scale_factor
        w = int(x.shape[-1]) * self.vae_scale_factor
        crop_top = int(getattr(shared.opts, 'sdxl_crop_top', 0) or 0)
        crop_left = int(getattr(shared.opts, 'sdxl_crop_left', 0) or 0)
        ids = torch.tensor([[h, w, crop_top, crop_left, h, w]], dtype=dtype)
        return ids.repeat(int(x.shape[0]), 1)

    def forward(self, x, timesteps, context=None, y=None, control=None, transformer_options={}, **kwargs):
        if control is not None:
            raise NotImplementedError(
                "OpenVINO UNet path does not support ControlNet (control residuals "
                "cannot cross the compiled graph). Disable ControlNet or turn off "
                "OpenVINO (Settings > Intel Arc > openvino_enable)."
            )

        out_device, out_dtype = x.device, x.dtype

        # OV runtime consumes CPU tensors; it runs its own precision on the target
        # device. Keep it simple and numerically safe with float32 on CPU.
        sample = x.detach().to(device="cpu", dtype=torch.float32)
        # The exported OV UNet has a scalar timestep port (shape [1]) and broadcasts
        # it across the batch, exactly like optimum's own pipeline. Forge hands us a
        # per-batch timestep tensor (shape [B], e.g. [2] for cond+uncond); in standard
        # txt2img/img2img every batch item shares the same timestep, so collapse it to
        # a single element. Passing [B] would fail: "[GPU] ... model input (shape=[1])
        # and tensor (shape=[2]) are incompatible".
        timestep = timesteps.detach().to(device="cpu", dtype=torch.float32).reshape(-1)[:1]
        encoder_hidden_states = context.detach().to(device="cpu", dtype=torch.float32)

        inputs = dict(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False,
        )

        if self.is_sdxl:
            if y is None:
                raise ValueError("OpenVINO SDXL UNet requires the pooled/time conditioning vector `y`.")
            inputs["text_embeds"] = y[..., :SDXL_TEXT_EMBED_DIM].detach().to(device="cpu", dtype=torch.float32)
            inputs["time_ids"] = self._build_time_ids(x, dtype=torch.float32)

        output = self.ov_unet(**inputs)

        # optimum returns a ModelOutput (an OrderedDict subclass) even when
        # return_dict=False, and the UNet's noise key is not necessarily "sample"
        # (it is often "out_sample"), so key-name/attr lookups are unreliable. Unwrap
        # the single noise tensor generically: dict-like -> first value.
        if hasattr(output, "sample") and torch.is_tensor(getattr(output, "sample")):
            noise = output.sample
        elif isinstance(output, dict):
            noise = next(iter(output.values()))
        elif isinstance(output, (tuple, list)):
            noise = output[0]
        else:
            noise = output

        if not torch.is_tensor(noise):
            noise = torch.as_tensor(noise)
        return noise.to(device=out_device, dtype=out_dtype)


def _quantization_config(bits):
    """Build an OVWeightQuantizationConfig for INT8/INT4 UNet compression, or None.

    Weight-only quantization (dataset=None) is offline-safe. bits=8 halves and
    bits=4 quarters the UNet weight memory vs FP16. A calibration dataset (hybrid
    quantization) yields larger speedups but needs network access; expose it via
    the `openvino_int8_dataset` option when set (applies to the INT8 path).

    For INT4, group_size=64 is a conservative default that keeps quality closer to
    INT8 than the coarser per-channel scheme; ratio=1.0 quantizes all eligible
    layers to 4-bit (no mixed INT8 fallback) so the VRAM saving is fully realized.
    """
    if bits not in (4, 8):
        return None
    try:
        from optimum.intel import OVWeightQuantizationConfig
    except ImportError:
        logger.warning("[OpenVINO] Quantization requested but OVWeightQuantizationConfig unavailable; skipping.")
        return None
    if bits == 8:
        dataset = getattr(shared.opts, 'openvino_int8_dataset', '') or None
        return OVWeightQuantizationConfig(bits=8, dataset=dataset)
    # INT4 weight-only.
    return OVWeightQuantizationConfig(bits=4, group_size=64, ratio=1.0)


def _export_ir(checkpoint_path, ir_dir, is_sdxl):
    """One-time export of a single-file checkpoint to an OpenVINO IR pipeline."""
    import gc
    import tempfile
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    PipelineClass = StableDiffusionXLPipeline if is_sdxl else StableDiffusionPipeline
    OVPipelineClass = OVStableDiffusionXLPipeline if is_sdxl else OVStableDiffusionPipeline

    print(f"[OpenVINO] Converting {os.path.basename(checkpoint_path)} to OpenVINO IR (one-time)...")
    # NOTE: do NOT pass load_safety_checker=False. In diffusers >=0.30 the guard is
    # `if load_safety_checker is not None`, so passing it *False* still triggers the
    # (deprecated) CompVis safety-checker download and crashes headless. Omitting the
    # kwarg is the only way to actually skip it; SDXL has no safety_checker anyway.
    #
    # Load in fp16: a full fp32 SDXL pipeline (~13 GB) OOMs save_pretrained on a
    # 32 GB headless box. The OV GPU export targets fp16 weights regardless, so
    # fp16 here halves peak RAM without changing the exported precision. We also
    # free the diffusers pipe *before* the OV export so both graphs never coexist.
    pipe = PipelineClass.from_single_file(checkpoint_path, torch_dtype=torch.float16)
    with tempfile.TemporaryDirectory() as temp_dir:
        pipe.save_pretrained(temp_dir)
        del pipe
        gc.collect()
        # load_in_8bit defaults to True for >1B-param models in optimum-intel, so a
        # bare export of an SDXL UNet is already INT8 weight-compressed. Force it OFF
        # here: this dir is the *FP16* base. INT8 is produced separately, on demand,
        # by _ensure_quantized_ir so the precisions are cleanly distinct and cached.
        ov_pipe = OVPipelineClass.from_pretrained(temp_dir, export=True, load_in_8bit=False)
        ov_pipe.save_pretrained(ir_dir)
        del ov_pipe
        gc.collect()
    print(f"[OpenVINO] IR saved to {ir_dir}")


def _ensure_quantized_ir(base_ir_dir, quant_ir_dir, is_sdxl, bits):
    """Produce and cache an INT8/INT4-quantized IR pipeline from the base IR."""
    if os.path.exists(os.path.join(quant_ir_dir, "model_index.json")):
        return
    quant_cfg = _quantization_config(bits)
    if quant_cfg is None:
        raise RuntimeError(f"INT{bits} requested but NNCF quantization config could not be built.")
    OVPipelineClass = OVStableDiffusionXLPipeline if is_sdxl else OVStableDiffusionPipeline
    print(f"[OpenVINO] Quantizing UNet to INT{bits} via NNCF (one-time)...")
    ov_pipe = OVPipelineClass.from_pretrained(base_ir_dir, quantization_config=quant_cfg)
    ov_pipe.save_pretrained(quant_ir_dir)
    del ov_pipe
    print(f"[OpenVINO] INT{bits} IR saved to {quant_ir_dir}")


def get_components(checkpoint_path, model_hash, is_sdxl=False):
    """Return {'unet': OpenVINOUNetWrapper} for the loader to overwrite, or None.

    Only the UNet is provided; the loader keeps the torch text encoder(s) and VAE.
    """
    if not OPENVINO_AVAILABLE:
        return None

    try:
        base_ir_dir = get_cache_dir(model_hash, int8=False)
        if not os.path.exists(os.path.join(base_ir_dir, "model_index.json")):
            _export_ir(checkpoint_path, base_ir_dir, is_sdxl)

        # INT4 takes precedence over INT8 when both are set.
        use_int4 = int4_enabled()
        use_int8 = int8_enabled() and not use_int4
        if use_int4:
            ir_dir = get_cache_dir(model_hash, int4=True)
            _ensure_quantized_ir(base_ir_dir, ir_dir, is_sdxl, bits=4)
        elif use_int8:
            ir_dir = get_cache_dir(model_hash, int8=True)
            _ensure_quantized_ir(base_ir_dir, ir_dir, is_sdxl, bits=8)
        else:
            ir_dir = base_ir_dir

        print(f"[OpenVINO] Loading IR from {ir_dir} (INT8={use_int8}, INT4={use_int4})...")
        OVPipelineClass = OVStableDiffusionXLPipeline if is_sdxl else OVStableDiffusionPipeline
        ov_config = _ov_load_config(ir_dir)
        try:
            ov_pipe = OVPipelineClass.from_pretrained(ir_dir, device="GPU", ov_config=ov_config)
        except Exception as e:
            print(f"[OpenVINO] GPU load failed ({e}); falling back to AUTO device.")
            ov_pipe = OVPipelineClass.from_pretrained(ir_dir, ov_config=ov_config)

        if not hasattr(ov_pipe, 'unet') or ov_pipe.unet is None:
            print("[OpenVINO] Loaded pipeline has no UNet; aborting OV path.")
            return None

        unet_config = getattr(ov_pipe.unet, 'config', {})
        wrapper = OpenVINOUNetWrapper(ov_pipe.unet, unet_config, is_sdxl=is_sdxl)
        print(f"[OpenVINO] UNet ready (SDXL={is_sdxl}). VAE and text encoder stay on torch/XPU.")
        return {'unet': wrapper}

    except Exception as e:
        print(f"[OpenVINO] Setup failed: {e}")
        import traceback
        traceback.print_exc()
        return None
