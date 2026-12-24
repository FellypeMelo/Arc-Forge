"""
Arc-Forge Models Registry & Header-Only Auto-Detector
=====================================================
Fast inspection of checkpoints (.safetensors/.gguf/Diffusers folders) and LoRAs
without loading full weights into RAM, plus declarative recipes and automated
dependency resolution/download for Intel Arc GPUs.
"""

from dataclasses import dataclass, asdict
import hashlib
import json
import os
import struct
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RECIPES_PATH = os.path.join(_REPO_ROOT, "models", "recipes.toml")


def load_recipes(recipes_path: str = DEFAULT_RECIPES_PATH) -> dict:
    if not os.path.exists(recipes_path):
        return {"recipes": {}, "shared_dependencies": {}}
    with open(recipes_path, "rb") as f:
        return tomllib.load(f)


def read_safetensors_header(path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Read ONLY the JSON header of a .safetensors file (zero tensor allocation).
    Returns (metadata_dict, tensor_entries_dict).
    """
    with open(path, "rb") as f:
        length_bytes = f.read(8)
        if len(length_bytes) < 8:
            raise ValueError(f"Invalid safetensors file (too small): {path}")
        (header_len,) = struct.unpack("<Q", length_bytes)
        if header_len > 128 * 1024 * 1024:
            raise ValueError(f"Safetensors header unreasonably large ({header_len} bytes): {path}")
        header_raw = f.read(header_len)
    header = json.loads(header_raw.decode("utf-8"))
    metadata = header.pop("__metadata__", {}) or {}
    return metadata, header


def read_gguf_header(path: str) -> Tuple[int, List[str]]:
    """
    Read GGUF magic/version and tensor names using packages_3rdparty/gguf if
    available, or fast binary check. Returns (tensor_count, tensor_names).
    """
    try:
        from gguf import GGUFReader

        reader = GGUFReader(path, "r")
        names = [str(t.name) for t in reader.tensors]
        return len(names), names
    except Exception:
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a valid GGUF file: {path}")
        return 0, []


def classify_model_keys(
    keys: Iterable[str],
    metadata: Optional[Dict[str, Any]] = None,
    filename: str = "",
) -> str:
    """
    Classify a checkpoint/GGUF into an Arc-Forge recipe key using header keys
    and metadata only.
    """
    key_list = list(keys)
    key_set = set(key_list)
    meta = metadata or {}
    fname_lower = os.path.basename(filename).lower()

    # Metadata hints
    arch_hint = str(meta.get("modelspec.architecture", "") or meta.get("ss_base_model_version", "")).lower()
    if "anima" in arch_hint or "anima" in fname_lower:
        return "anima_turbo" if ("turbo" in fname_lower or "turbo" in arch_hint) else "anima"
    if "moss" in arch_hint or "moss" in fname_lower:
        return "moss_image"
    if "z-image-turbo" in fname_lower or "z_image_turbo" in fname_lower:
        return "z_image_turbo"
    if "z-image" in fname_lower or "z_image" in fname_lower or "zimage" in fname_lower:
        return "z_image"

    # Anima 2B (Cosmos-DiT + llm_adapter) markers
    if any("llm_adapter." in k for k in key_list) and any("adaln_modulation_self_attn." in k for k in key_list):
        return "anima_turbo" if "turbo" in fname_lower else "anima"

    # MOSS-Image markers (5B single-stream DiT + Qwen3.5 or flux2 VAE)
    if any("moss" in k.lower() for k in key_list[:200]) or (
        any(k.startswith("transformer_blocks.") or k.startswith("layers.") for k in key_list)
        and any("qwen3_5" in k.lower() or "flux2" in k.lower() for k in key_list)
    ):
        return "moss_image"

    # Z-Image markers
    if any(k.startswith("transformer.x_embedder") or k.startswith("x_embedder.") for k in key_list) and any(
        k.startswith("noise_refiner.") or k.startswith("transformer.noise_refiner") or k.startswith("text_encoder.model.embed_tokens")
        for k in key_list
    ):
        return "z_image_turbo" if "turbo" in fname_lower else "z_image"

    # Chroma (distilled Flux variant without guidance_in)
    if any("distilled_guidance_layer" in k for k in key_list) or "chroma" in fname_lower:
        return "chroma"

    # Flux
    if any("double_blocks.0" in k or "transformer_blocks.0.attn.add_k_proj" in k for k in key_list):
        if "schnell" in fname_lower:
            return "flux_schnell"
        return "flux_dev"

    # SD3 / SD3.5
    if any("joint_blocks.0" in k for k in key_list):
        return "sd35"

    # SDXL vs SD1.5
    if (
        "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight" in key_set
        or any(k.startswith("conditioner.embedders.1.") or "label_emb.0.0.weight" in k for k in key_list)
    ):
        return "sdxl"

    if any(k.startswith("model.diffusion_model.input_blocks.") or k.startswith("input_blocks.") for k in key_list):
        return "sd15"

    return "unknown"


@dataclass
class ModelEntry:
    name: str
    path: str
    format: str  # "safetensors" | "gguf" | "diffusers" | "ckpt"
    arch: str
    size_mb: float
    family: str
    recipe: dict
    missing_dependencies: List[dict]

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_model_recipe(arch: str, filename: str, recipes: dict) -> dict:
    """
    Resolve model defaults from `recipes.toml`, adjusting step counts & CFG for
    distilled/turbo checkpoints (e.g. SDXL Turbo, SDXL Lightning, LCM, Schnell).
    """
    recipe = dict(recipes.get(arch, recipes.get("diffusers_generic", {})))
    low = (filename or "").lower()
    turbo_tokens = ("turbo", "lightning", "schnell", "lcm", "hyper", "dmd", "2step", "4step", "6step", "8step")
    is_turbo = arch in ("flux_schnell", "z_image_turbo", "anima_turbo") or any(tok in low for tok in turbo_tokens)

    if is_turbo:
        recipe["speed_class"] = "turbo"
        if arch not in ("flux_schnell", "z_image_turbo", "anima_turbo"):
            if "2step" in low:
                steps = 2
            elif "4step" in low or "turbo" in low or "dmd" in low or "schnell" in low:
                steps = 4
            elif "6step" in low:
                steps = 6
            else:
                steps = 8
            recipe["default_steps"] = steps
            recipe["default_cfg"] = 1.5 if steps <= 4 else 2.0
    else:
        recipe["speed_class"] = "standard"

    return recipe


def check_missing_dependencies(
    arch: str,
    shared_dir: str,
    total_vram_gb: float = 12.0,
    recipes_data: Optional[dict] = None,
) -> List[dict]:
    """
    Check which shared text encoders / VAEs required by `arch` are not yet
    present under `shared_dir`, recommending Q4 on <=12GB Arc GPUs.
    """
    data = recipes_data or load_recipes()
    recipe = data.get("recipes", {}).get(arch, {})
    shared_deps = data.get("shared_dependencies", {})
    missing = []

    use_q4 = total_vram_gb <= 13.0
    for dep_id in recipe.get("dependencies", []):
        dep = shared_deps.get(dep_id)
        if not dep:
            continue
        target_dir = os.path.join(shared_dir, dep["subdir"])
        present = False
        if os.path.isdir(target_dir):
            for fn in os.listdir(target_dir):
                if fn.endswith((".safetensors", ".gguf", ".bin", ".json")):
                    present = True
                    break
        if not present:
            variant = "q4" if (use_q4 and "hf_repo_q4" in dep) else "fp16"
            missing.append(
                {
                    "id": dep_id,
                    "display_name": dep.get("display_name", dep_id),
                    "kind": dep.get("kind", "component"),
                    "recommended_variant": variant,
                    "approx_size_mb": dep.get(f"approx_size_mb_{variant}", dep.get("approx_size_mb_fp16", 0)),
                    "target_dir": target_dir,
                    "hf_repo": dep.get(f"hf_repo_{variant}", ""),
                    "hf_file": dep.get(f"hf_file_{variant}", ""),
                    "hf_subfolder": dep.get(f"hf_subfolder_{variant}", ""),
                }
            )
    return missing


def scan_models(
    models_dir: str,
    shared_dir: Optional[str] = None,
    total_vram_gb: float = 12.0,
    recipes_path: str = DEFAULT_RECIPES_PATH,
) -> List[ModelEntry]:
    """Scan checkpoints, GGUFs, and Diffusers directories under `models_dir`."""
    data = load_recipes(recipes_path)
    recipes = data.get("recipes", {})
    shared_root = shared_dir or os.path.join(models_dir, "shared")
    results: List[ModelEntry] = []

    if not os.path.isdir(models_dir):
        return results

    for root, dirs, files in os.walk(models_dir):
        rel = os.path.relpath(root, models_dir)
        # Skip shared dependencies, Lora, VAE-approx, VAE, ControlNet, embeddings
        top_part = rel.split(os.sep)[0] if rel != "." else ""
        if top_part in ("shared", "Lora", "VAE-approx", "VAE", "ControlNet", "embeddings"):
            dirs[:] = []
            continue

        # Diffusers folder detection (standard or modular pipeline)
        idx_file = (
            "modular_model_index.json"
            if "modular_model_index.json" in files
            else ("model_index.json" if "model_index.json" in files else None)
        )
        if idx_file is not None:
            arch = "diffusers_generic"
            try:
                with open(os.path.join(root, idx_file), "r", encoding="utf-8") as f:
                    idx = json.load(f)
                cls_name = str(idx.get("_class_name", "")).lower()
                root_lower = root.lower()
                if "anima" in cls_name or "anima" in root_lower:
                    arch = "anima_turbo" if "turbo" in root_lower else "anima"
                elif "moss" in cls_name:
                    arch = "moss_image"
                elif "zimage" in cls_name:
                    arch = "z_image"
                elif "flux" in cls_name:
                    arch = "flux_dev"
                elif "stablediffusionxl" in cls_name:
                    arch = "sdxl"
                elif "stablediffusion3" in cls_name:
                    arch = "sd35"
                elif "stablediffusion" in cls_name:
                    arch = "sd15"
            except Exception:
                pass
            dir_bytes = sum(
                os.path.getsize(os.path.join(r, fn))
                for r, _, fns in os.walk(root)
                for fn in fns
            )
            recipe = resolve_model_recipe(arch, rel, recipes)
            results.append(
                ModelEntry(
                    name=rel,
                    path=root,
                    format="diffusers",
                    arch=arch,
                    size_mb=round(dir_bytes / (1024 * 1024), 1),
                    family=recipe.get("family", "generic"),
                    recipe=recipe,
                    missing_dependencies=check_missing_dependencies(arch, shared_root, total_vram_gb, data),
                )
            )
            dirs[:] = []
            continue

        for fn in sorted(files):
            low = fn.lower()
            full_path = os.path.join(root, fn)
            rel_name = os.path.relpath(full_path, models_dir)
            size_mb = round(os.path.getsize(full_path) / (1024 * 1024), 1)
            arch = "unknown"
            fmt = None

            if low.endswith(".safetensors"):
                fmt = "safetensors"
                try:
                    meta, header = read_safetensors_header(full_path)
                    arch = classify_model_keys(header.keys(), meta, fn)
                except Exception:
                    arch = "unknown"
            elif low.endswith(".gguf"):
                fmt = "gguf"
                try:
                    _, names = read_gguf_header(full_path)
                    arch = classify_model_keys(names, None, fn)
                except Exception:
                    arch = "unknown"
            elif low.endswith((".ckpt", ".pt")):
                fmt = "ckpt"
                arch = "sdxl" if "xl" in low else "sd15"

            if fmt is None:
                continue

            recipe = resolve_model_recipe(arch, fn, recipes)
            results.append(
                ModelEntry(
                    name=rel_name,
                    path=full_path,
                    format=fmt,
                    arch=arch,
                    size_mb=size_mb,
                    family=recipe.get("family", "generic"),
                    recipe=recipe,
                    missing_dependencies=check_missing_dependencies(arch, shared_root, total_vram_gb, data),
                )
            )

    return results


def scan_loras(lora_dir: str) -> List[dict]:
    """Scan `models/Lora/` and extract safetensors LoRA metadata & trigger words."""
    loras: List[dict] = []
    if not os.path.isdir(lora_dir):
        return loras

    for root, _, files in os.walk(lora_dir):
        for fn in sorted(files):
            if not fn.lower().endswith((".safetensors", ".pt", ".ckpt")):
                continue
            full_path = os.path.join(root, fn)
            rel_name = os.path.relpath(full_path, lora_dir)
            base_model = "unknown"
            triggers: List[str] = []
            network_module = ""

            if fn.lower().endswith(".safetensors"):
                try:
                    meta, _ = read_safetensors_header(full_path)
                    base_model = str(meta.get("ss_base_model_version", meta.get("modelspec.architecture", "unknown")))
                    network_module = str(meta.get("ss_network_module", ""))
                    tag_freq_raw = meta.get("ss_tag_frequency")
                    if tag_freq_raw:
                        freq_obj = json.loads(tag_freq_raw) if isinstance(tag_freq_raw, str) else tag_freq_raw
                        counts: Dict[str, int] = {}
                        for _, tags in (freq_obj or {}).items():
                            if isinstance(tags, dict):
                                for tag, cnt in tags.items():
                                    counts[tag] = counts.get(tag, 0) + int(cnt)
                        triggers = [t for t, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:8]]
                except Exception:
                    pass

            loras.append(
                {
                    "name": os.path.splitext(rel_name)[0],
                    "filename": rel_name,
                    "path": full_path,
                    "size_mb": round(os.path.getsize(full_path) / (1024 * 1024), 1),
                    "base_model": base_model,
                    "network_module": network_module,
                    "trigger_words": triggers,
                }
            )
    return loras


def download_dependency(
    dep_id: str,
    variant: str,
    shared_dir: str,
    recipes_path: str = DEFAULT_RECIPES_PATH,
    progress_cb: Optional[Callable[[str, float, str], None]] = None,
    expected_sha256: Optional[str] = None,
) -> str:
    """
    Download a shared text encoder or VAE dependency into `shared_dir`.
    Returns the target directory or downloaded file path.
    """
    data = load_recipes(recipes_path)
    dep = data.get("shared_dependencies", {}).get(dep_id)
    if not dep:
        raise KeyError(f"Unknown shared dependency: {dep_id}")

    repo_id = dep.get(f"hf_repo_{variant}") or dep.get("hf_repo_fp16")
    filename = dep.get(f"hf_file_{variant}") or dep.get("hf_file_fp16")
    subfolder = dep.get(f"hf_subfolder_{variant}") or dep.get("hf_subfolder_fp16")
    target_dir = os.path.join(shared_dir, dep["subdir"])
    os.makedirs(target_dir, exist_ok=True)

    if progress_cb:
        progress_cb(dep_id, 0.05, f"Downloading {dep_id} ({variant}) from {repo_id}")

    from huggingface_hub import hf_hub_download, snapshot_download

    if filename:
        out_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=target_dir,
            local_dir_use_symlinks=False,
        )
        if expected_sha256:
            h = hashlib.sha256()
            with open(out_path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            if h.hexdigest().lower() != expected_sha256.lower():
                raise ValueError(f"SHA256 mismatch for {out_path}")
        if progress_cb:
            progress_cb(dep_id, 1.0, f"Downloaded {filename}")
        return out_path

    allow_patterns = [f"{subfolder}/*"] if subfolder else None
    snapshot_download(
        repo_id=repo_id,
        local_dir=target_dir,
        local_dir_use_symlinks=False,
        allow_patterns=allow_patterns,
    )
    if progress_cb:
        progress_cb(dep_id, 1.0, f"Downloaded {repo_id}")
    return target_dir
