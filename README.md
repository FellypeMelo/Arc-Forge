# Arc-Forge

> **Intel Arc-Optimized Stable Diffusion WebUI Forge**

A fork of [Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) with first-class Intel Arc GPU support.

---

## 🚀 One-Step Installation

### Windows

```powershell
git clone https://github.com/FellypeMelo/Arc-Forge
cd Arc-Forge
.\webui-user.bat
```

### Linux

```bash
git clone https://github.com/FellypeMelo/Arc-Forge
cd Arc-Forge
./webui.sh
```

**That's it!** Arc-Forge will automatically:
- ✅ Detect your Intel Arc GPU (B580, A770, A750, etc.)
- ✅ Apply optimal VRAM settings
- ✅ Enable tiled VAE if needed (prevents OOM)

---

## ⚙️ PyTorch Version (Optional)

Choose between **stable** or **nightly** PyTorch builds:

```powershell
.\install-pytorch-xpu.bat
```

| Version | Best For |
|---------|----------|
| **Stable** | Reliability, production use |
| **Nightly** | Latest features, experimental |

---

## 🎯 Supported GPUs

| GPU | VRAM | Status | Notes |
|-----|------|--------|-------|
| **Arc B580** | 12GB | ✅ Excellent | Best for SDXL |
| **Arc B570** | 10GB | ✅ Great | Good for SDXL |
| **Arc A770** | 16GB | ✅ Excellent | Best overall |
| **Arc A750** | 8GB | ✅ Good | Use with low-vram mode |
| **Arc A580** | 8GB | ✅ Good | Use with low-vram mode |
| **Arc A380** | 6GB | ⚡ Limited | SD 1.5 recommended |
| **Arc A310** | 4GB | ⚡ Very Limited | SD 1.5 only |

> 💡 **NVIDIA GPUs are also supported** - Arc-Forge maintains full compatibility with CUDA.

---

## ⚡ Quick Troubleshooting

### Out of Memory (OOM)?

Add `--always-low-vram` to your launch arguments in `webui-user.bat`:

```batch
set COMMANDLINE_ARGS=--skip-torch-cuda-test --always-low-vram
```

### Still crashing?

Enable tiled VAE in the UI:
1. Open **"Never OOM Integrated"** section
2. Check **"Enabled for VAE (always tiled)"**

---

## 🛠️ Requirements

- **GPU**: Intel Arc A-series or B-series (or NVIDIA)
- **OS**: Windows 10/11 or Linux
- **Python**: 3.10.x
- **Drivers**: Latest Intel GPU drivers

### Install Intel GPU Drivers

- **Windows**: [Intel Arc Graphics Driver](https://www.intel.com/content/www/us/en/download/785597/intel-arc-iris-xe-graphics-windows.html)
- **Linux**: Follow [Intel's Linux guide](https://dgpu-docs.intel.com/)

---

## 📊 Performance Tips

1. **Use FP16** - Arc-Forge defaults to FP16 (see "Intel Arc" section in Settings; FP8 is experimental)
2. **Enable SDP Attention** - `--opt-sdp-attention` (auto-enabled)
3. **Token Merging** - Set ratio to 0.4-0.5 for faster generation
4. **Close other apps** - Free up VRAM for generation

---

## 🔧 Arc-Forge Optimizations

Compared to standard Forge, Arc-Forge includes:

| Feature | Description |
|---------|-------------|
| 🧠 **Auto GPU Detection** | Identifies your Arc model automatically |
| ⚙️ **Smart Defaults** | Optimal VRAM and VAE settings per GPU |
| 🔄 **4GB Chunk Fix** | Chunked attention workaround for Arc's single-allocation limit |
| 💾 **Better Memory** | Block-level offload + XPU memory management |
| 🖼️ **NHWC Layout** | channels_last: 1.73x faster on B580 (SD1.5, measured) |
| ⚡ **OpenVINO (experimental)** | Optional inference path, off by default |

---

## 📖 Project Docs

| Doc | Content |
|-----|---------|
| [STATE.md](STATE.md) | Current state, prioritized backlog, blockers |
| [QUALITY.md](QUALITY.md) | Quality gates for every change |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components and data flow |
| [docs/DECISIONS.md](docs/DECISIONS.md) | ADRs (why native XPU and not IPEX, etc.) |
| [docs/API.md](docs/API.md) | CLI flags + REST API (`/sdapi/v1/*`) |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Performance log (schema + results) |

---

## 📚 Original Forge Documentation

Arc-Forge is based on Stable Diffusion WebUI Forge. For general usage:

- [Flux Tutorial](https://github.com/lllyasviel/stable-diffusion-webui-forge/discussions/981)
- [ControlNet Guide](https://github.com/lllyasviel/stable-diffusion-webui-forge/discussions/932)
- [Extension List](https://github.com/lllyasviel/stable-diffusion-webui-forge/discussions/1754)

---

## 📝 License

Same license as [Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge).

---

## 🙏 Credits

- [lllyasviel](https://github.com/lllyasviel) - Original Forge
- [AUTOMATIC1111](https://github.com/AUTOMATIC1111) - Original WebUI
- Intel Arc Community

---

<p align="center">
  <b>Arc-Forge</b> - Making Stable Diffusion accessible on Intel Arc GPUs
</p>
