import gradio as gr
from modules import shared, script_callbacks
import torch

def on_ui_settings():
    print("[Arc-Forge] Registering UI Settings...")
    section = ('arc_xpu', "Intel Arc")
    
    shared.opts.add_option(
        "arc_precision_mode",
        shared.OptionInfo(
            "Auto (FP16)", 
            "Precision Mode (Requires Restart)", 
            gr.Dropdown, 
            lambda: {"choices": ["Auto (FP16)", "FP8 (Turbo)"]}, 
            section=section
        ).info("Auto uses FP16 (Stable). FP8 is Experimental (B580+).")
    )

    shared.opts.add_option(
        "arc_memory_headroom",
        shared.OptionInfo(
            2048, 
            "Memory Governor Headroom (MB)", 
            gr.Slider, 
            {"minimum": 512, "maximum": 4096, "step": 128}, 
            section=section
        ).info("Amount of VRAM to keep free. Higher = Safer.")
    )

    shared.opts.add_option(
        "arc_logging_verbose",
        shared.OptionInfo(
            False, 
            "Enable Verbose XPU Logging", 
            gr.Checkbox, 
            section=section
        )
    )

    shared.opts.add_option(
        "arc_enable_native_attention",
        shared.OptionInfo(
            True,
            "Enable Native XPU Chunked Attention",
            gr.Checkbox,
            section=section
        ).info("Works around Arc's 4GB single-allocation driver limit. Disable only for debugging (falls back to standard PyTorch/xformers attention dispatch).")
    )

    shared.opts.add_option(
        "arc_vae_caching",
        shared.OptionInfo(
            False,
            "Enable VAE Tile Content Cache",
            gr.Checkbox,
            section=section
        ).info("Skips redundant VAE decodes for byte-identical latents. Exact-match cache, not perceptual/fuzzy. Off by default: the only wired-in call sites today (final image decode, hires-fix decode) always see a unique latent, so every lookup is a guaranteed miss that still pays a blocking device-to-host hash -- pure overhead, no benefit, until this is wired into the live-preview decode path where repeated identical frames can actually occur.")
    )

    shared.opts.add_option(
        "arc_channels_last",
        shared.OptionInfo(
            True,
            "Use channels_last (NHWC) Memory Format",
            gr.Checkbox,
            section=section
        ).info("Validated on real Arc B580 hardware: 1.73x faster warm generation (SD1.5), correct output. Auto-applies only to the validated SD1.x/SD2.x UNet architecture; SDXL/SD3/Flux/Chroma/unknown architectures are automatically skipped (logged, not silent) unless you enable 'Force channels_last on all architectures' below.")
    )

    shared.opts.add_option(
        "arc_channels_last_force_all_architectures",
        shared.OptionInfo(
            False,
            "Force channels_last on all architectures (SDXL/SD3/Flux/unknown)",
            gr.Checkbox,
            section=section
        ).info("Overrides the SD1/SD2-only allowlist above and applies channels_last to every architecture, including SDXL/SD3/Flux/Chroma, even though it has not been hardware-validated there. Off by default -- only enable if you've confirmed it doesn't regress on your model/hardware.")
    )

    shared.opts.add_option(
        "openvino_enable",
        shared.OptionInfo(
            False,
            "Enable OpenVINO UNet acceleration (Experimental, Requires Restart)",
            gr.Checkbox,
            section=section
        ).info("Runs the UNet through the OpenVINO runtime (IR cached under models/OpenVINO). Text encoder and VAE stay on torch/XPU. LoRA and ControlNet are NOT supported on this path (ControlNet raises an explicit error).")
    )

    shared.opts.add_option(
        "openvino_int8",
        shared.OptionInfo(
            False,
            "OpenVINO INT8 UNet (NNCF, Experimental)",
            gr.Checkbox,
            section=section
        ).info("Quantizes the OpenVINO UNet to INT8 via NNCF (weight compression). Halves UNet weight memory; speedup depends on model/hardware. Requires OpenVINO enabled. A separate INT8 IR is cached under models/OpenVINO/<hash>_int8.")
    )

    shared.opts.add_option(
        "openvino_int8_dataset",
        shared.OptionInfo(
            "",
            "OpenVINO INT8 calibration dataset (optional)",
            gr.Textbox,
            section=section
        ).info("Leave empty for offline weight-only INT8. Set to a dataset name (e.g. 'conceptual_captions') for hybrid quantization with larger speedup -- requires network access on first quantization.")
    )

script_callbacks.on_ui_settings(on_ui_settings)

# Arc-Forge: Apply Settings to Backend
# This breaks the circular dependency between backend <-> modules
try:
    from backend.xpu import config
    
    # 1. Apply immediately on load (if shared.opts is ready)
    if hasattr(shared.opts, "arc_precision_mode"):
        config.set_precision_mode(shared.opts.arc_precision_mode)
        print(f"[Arc-Forge] Precision Mode Set: {shared.opts.arc_precision_mode}")

    # 2. Register callback to apply when settings change/load
    def on_app_started(demo, app):
        mode = getattr(shared.opts, "arc_precision_mode", "Auto (FP16)")
        config.set_precision_mode(mode)
        print(f"[Arc-Forge] Precision Mode Applied: {mode}")

        native_attention = getattr(shared.opts, "arc_enable_native_attention", True)
        config.set_native_attention_enabled(native_attention)
        if not native_attention:
            print("[Arc-Forge] Native XPU Chunked Attention disabled by user setting.")

        channels_last = getattr(shared.opts, "arc_channels_last", True)
        config.set_channels_last_enabled(channels_last)
        if channels_last:
            print("[Arc-Forge] channels_last memory format enabled (experimental; SD1/SD2 architectures only unless forced).")

        channels_last_force_all = getattr(shared.opts, "arc_channels_last_force_all_architectures", False)
        config.set_channels_last_force_all_architectures(channels_last_force_all)
        if channels_last_force_all:
            print("[Arc-Forge] channels_last forced on ALL architectures (SDXL/SD3/Flux/unknown included) by user setting.")

    script_callbacks.on_app_started(on_app_started)

except Exception as e:
    print(f"[Arc-Forge] Error applying settings: {e}")
