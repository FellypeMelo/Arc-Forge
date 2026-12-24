use axum::{
    extract::{Path as AxumPath, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::RwLock;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Preset {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub loras: Vec<Value>,
    #[serde(default = "default_dim")]
    pub width: u32,
    #[serde(default = "default_dim")]
    pub height: u32,
    #[serde(default = "default_steps")]
    pub steps: u32,
    #[serde(default = "default_cfg")]
    pub cfg_scale: f64,
    #[serde(default = "default_auto")]
    pub sampler: String,
    #[serde(default = "default_auto")]
    pub vram_profile: String,
    #[serde(default)]
    pub negative_prompt: String,
    #[serde(default)]
    pub prompt_prefix: String,
    #[serde(default)]
    pub prompt_suffix: String,
    #[serde(default = "default_one")]
    pub upscale_factor: f64,
    #[serde(default)]
    pub hires_upscaler: Option<String>,
    #[serde(default)]
    pub hires_steps: u32,
    #[serde(default = "default_hires_denoise")]
    pub hires_denoise: f64,
    #[serde(default)]
    pub builtin: bool,
}

fn default_dim() -> u32 {
    1024
}
fn default_steps() -> u32 {
    20
}
fn default_cfg() -> f64 {
    6.5
}
fn default_auto() -> String {
    "auto".to_string()
}
fn default_one() -> f64 {
    1.0
}
fn default_hires_denoise() -> f64 {
    0.42
}

pub fn validate_preset_name(raw: &str) -> Result<String, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return Err("Preset name must be 1..=64 characters");
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err("Preset name must contain only ASCII letters, digits, '_' or '-'");
    }
    Ok(trimmed.to_string())
}

fn builtin_presets() -> Vec<Preset> {
    vec![
        Preset {
            name: "fast_draft".to_string(),
            description: "Quick 768x768 draft for fast composition iteration on Intel Arc XPU.".to_string(),
            model: None,
            loras: Vec::new(),
            width: 768,
            height: 768,
            steps: 8,
            cfg_scale: 2.5,
            sampler: "auto".to_string(),
            vram_profile: "speed".to_string(),
            negative_prompt: String::new(),
            prompt_prefix: String::new(),
            prompt_suffix: String::new(),
            upscale_factor: 1.0,
            hires_upscaler: None,
            hires_steps: 0,
            hires_denoise: 0.42,
            builtin: true,
        },
        Preset {
            name: "editorial_1k".to_string(),
            description: "Balanced 1024x1024 SDXL/Lightning portrait & studio preset.".to_string(),
            model: None,
            loras: Vec::new(),
            width: 1024,
            height: 1024,
            steps: 20,
            cfg_scale: 5.5,
            sampler: "DPM++ 2M".to_string(),
            vram_profile: "auto".to_string(),
            negative_prompt: "blurry, watermark, low quality, deformed".to_string(),
            prompt_prefix: String::new(),
            prompt_suffix: String::new(),
            upscale_factor: 1.0,
            hires_upscaler: None,
            hires_steps: 0,
            hires_denoise: 0.42,
            builtin: true,
        },
        Preset {
            name: "flux_quality".to_string(),
            description: "High-detail FlowMatch preset tuned for FLUX.1 / Chroma / Z-Image.".to_string(),
            model: None,
            loras: Vec::new(),
            width: 1024,
            height: 1024,
            steps: 24,
            cfg_scale: 3.5,
            sampler: "FlowMatch Euler".to_string(),
            vram_profile: "auto".to_string(),
            negative_prompt: String::new(),
            prompt_prefix: String::new(),
            prompt_suffix: String::new(),
            upscale_factor: 1.0,
            hires_upscaler: None,
            hires_steps: 0,
            hires_denoise: 0.42,
            builtin: true,
        },
        Preset {
            name: "arc_4k_hires".to_string(),
            description: "VRAM-safe 1024x1024 base + 2x Hires Fix refine for crisp 2K+ posters.".to_string(),
            model: None,
            loras: Vec::new(),
            width: 1024,
            height: 1024,
            steps: 20,
            cfg_scale: 5.5,
            sampler: "auto".to_string(),
            vram_profile: "big_image".to_string(),
            negative_prompt: "blurry, compression artifacts, watermark".to_string(),
            prompt_prefix: String::new(),
            prompt_suffix: String::new(),
            upscale_factor: 2.0,
            hires_upscaler: None,
            hires_steps: 10,
            hires_denoise: 0.4,
            builtin: true,
        },
    ]
}

fn load_user_presets(path: &Path) -> HashMap<String, Preset> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return HashMap::new();
    };
    let Ok(list) = serde_json::from_str::<Vec<Preset>>(&text) else {
        return HashMap::new();
    };
    let mut map = HashMap::new();
    for mut p in list {
        if let Ok(name) = validate_preset_name(&p.name) {
            p.name = name.clone();
            p.builtin = false;
            map.insert(name, p);
        }
    }
    map
}

fn save_user_presets(path: &Path, map: &HashMap<String, Preset>) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Failed creating preset dir: {e}"))?;
    }
    let mut items: Vec<&Preset> = map.values().collect();
    items.sort_by(|a, b| a.name.cmp(&b.name));
    let json_text =
        serde_json::to_string_pretty(&items).map_err(|e| format!("Serialize presets failed: {e}"))?;
    std::fs::write(path, json_text).map_err(|e| format!("Failed writing presets file: {e}"))
}

#[derive(Clone)]
pub struct PresetState {
    file_path: PathBuf,
    user_presets: Arc<RwLock<HashMap<String, Preset>>>,
}

impl PresetState {
    pub fn new(outputs_dir: PathBuf) -> Self {
        let file_path = outputs_dir.join(".presets.json");
        let loaded = load_user_presets(&file_path);
        Self {
            file_path,
            user_presets: Arc::new(RwLock::new(loaded)),
        }
    }

    pub async fn list(&self) -> Vec<Preset> {
        let user = self.user_presets.read().await;
        let mut merged: HashMap<String, Preset> = builtin_presets()
            .into_iter()
            .map(|p| (p.name.clone(), p))
            .collect();
        for (k, v) in user.iter() {
            merged.insert(k.clone(), v.clone());
        }
        let mut out: Vec<Preset> = merged.into_values().collect();
        out.sort_by(|a, b| a.builtin.cmp(&b.builtin).reverse().then_with(|| a.name.cmp(&b.name)));
        out
    }

    pub async fn get(&self, name: &str) -> Option<Preset> {
        let clean = validate_preset_name(name).ok()?;
        if let Some(p) = self.user_presets.read().await.get(&clean) {
            return Some(p.clone());
        }
        builtin_presets().into_iter().find(|p| p.name == clean)
    }

    pub async fn save(&self, mut preset: Preset) -> Result<Preset, (StatusCode, String)> {
        let name = validate_preset_name(&preset.name).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        preset.name = name.clone();
        preset.builtin = false;
        preset.width = preset.width.clamp(64, 8192);
        preset.height = preset.height.clamp(64, 8192);
        preset.steps = preset.steps.clamp(1, 200);
        preset.upscale_factor = preset.upscale_factor.clamp(1.0, 8.0);
        preset.hires_denoise = preset.hires_denoise.clamp(0.0, 1.0);

        let mut guard = self.user_presets.write().await;
        guard.insert(name, preset.clone());
        save_user_presets(&self.file_path, &guard)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
        Ok(preset)
    }

    pub async fn delete(&self, name: &str) -> Result<String, (StatusCode, String)> {
        let clean = validate_preset_name(name).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        let mut guard = self.user_presets.write().await;
        if guard.remove(&clean).is_some() {
            save_user_presets(&self.file_path, &guard)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
            return Ok(clean);
        }
        if builtin_presets().iter().any(|p| p.name == clean) {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("Built-in preset '{clean}' cannot be deleted"),
            ));
        }
        Err((StatusCode::NOT_FOUND, format!("Preset not found: {clean}")))
    }
}

pub async fn list_presets_handler(State(state): State<PresetState>) -> Response {
    let presets = state.list().await;
    Json(json!({ "presets": presets })).into_response()
}

pub async fn save_preset_handler(
    State(state): State<PresetState>,
    Json(preset): Json<Preset>,
) -> Response {
    match state.save(preset).await {
        Ok(saved) => (StatusCode::OK, Json(saved)).into_response(),
        Err((code, msg)) => (code, Json(json!({ "error": msg }))).into_response(),
    }
}

pub async fn delete_preset_handler(
    State(state): State<PresetState>,
    AxumPath(name): AxumPath<String>,
) -> Response {
    match state.delete(&name).await {
        Ok(deleted) => Json(json!({ "deleted": deleted })).into_response(),
        Err((code, msg)) => (code, Json(json!({ "error": msg }))).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn manages_builtin_and_persisted_user_presets() {
        let tmp = std::env::temp_dir().join(format!("arc_forge_presets_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let st = PresetState::new(tmp.clone());
        let initial = st.list().await;
        assert_eq!(initial.len(), 4);
        assert!(st.get("fast_draft").await.is_some());

        // Builtin cannot be deleted
        assert_eq!(st.delete("fast_draft").await.unwrap_err().0, StatusCode::BAD_REQUEST);

        // Invalid name rejected
        let bad = Preset {
            name: "../evil".to_string(),
            description: String::new(),
            model: None,
            loras: Vec::new(),
            width: 1024,
            height: 1024,
            steps: 20,
            cfg_scale: 6.5,
            sampler: "auto".to_string(),
            vram_profile: "auto".to_string(),
            negative_prompt: String::new(),
            prompt_prefix: String::new(),
            prompt_suffix: String::new(),
            upscale_factor: 1.0,
            hires_upscaler: None,
            hires_steps: 0,
            hires_denoise: 0.42,
            builtin: false,
        };
        assert_eq!(st.save(bad).await.unwrap_err().0, StatusCode::BAD_REQUEST);

        // Save user preset & verify reload
        let custom = Preset {
            name: "anime_flux".to_string(),
            description: "Custom Flux anime setup".to_string(),
            model: Some("flux.safetensors".to_string()),
            loras: vec![json!({"name": "anime_v1", "weight": 0.7})],
            width: 1024,
            height: 1280,
            steps: 24,
            cfg_scale: 3.5,
            sampler: "FlowMatch Euler".to_string(),
            vram_profile: "auto".to_string(),
            negative_prompt: String::new(),
            prompt_prefix: "editorial ink, sharp linework".to_string(),
            prompt_suffix: "clean white paper".to_string(),
            upscale_factor: 1.0,
            hires_upscaler: None,
            hires_steps: 0,
            hires_denoise: 0.42,
            builtin: false,
        };
        st.save(custom).await.unwrap();

        let st2 = PresetState::new(tmp.clone());
        let loaded = st2.get("anime_flux").await.unwrap();
        assert_eq!(loaded.height, 1280);
        assert_eq!(loaded.prompt_prefix, "editorial ink, sharp linework");
        assert_eq!(loaded.prompt_suffix, "clean white paper");
        assert!(!loaded.builtin);

        assert_eq!(st2.delete("anime_flux").await.unwrap(), "anime_flux");
        assert!(st2.get("anime_flux").await.is_none());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
