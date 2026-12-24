use crate::{
    civitai::{self, CivitaiDownloadReq, CivitaiModelsQuery, CivitaiState},
    gallery::{self, GalleryState},
    hf::{HfDownloadReq, HfSearchQuery, HfState},
    jobs::{JobManager, JobRecord},
    presets::{Preset, PresetState},
    proxy::ProxyState,
    worker::WorkerSupervisor,
};
use axum::{
    body::Bytes,
    extract::State,
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use image::{DynamicImage, GenericImageView, ImageBuffer, Luma, Rgb, RgbImage};
use serde_json::{json, Value};
use std::{
    io::Cursor,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";
const SUPPORTED_PROTOCOL_VERSIONS: [&str; 3] = ["2025-03-26", "2025-06-18", "2024-11-05"];
static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct McpState {
    pub proxy: ProxyState,
    pub gallery: GalleryState,
    pub civitai: CivitaiState,
    pub hf: HfState,
    pub jobs: JobManager,
    pub presets: PresetState,
    pub supervisor: Arc<WorkerSupervisor>,
}

struct ToolError {
    invalid_params: bool,
    message: String,
}

impl ToolError {
    fn invalid_params(msg: impl Into<String>) -> Self {
        Self {
            invalid_params: true,
            message: msg.into(),
        }
    }

    fn runtime(msg: impl Into<String>) -> Self {
        Self {
            invalid_params: false,
            message: msg.into(),
        }
    }
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>, data: Option<Value>) -> Value {
    let mut err = json!({
        "code": code,
        "message": message.into(),
    });
    if let Some(d) = data {
        err["data"] = d;
    }
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": err,
    })
}

fn tool_text_result(payload: Value, is_error: bool) -> Value {
    let text = match payload {
        Value::String(s) => s,
        other => serde_json::to_string_pretty(&other).unwrap_or_else(|_| other.to_string()),
    };
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": is_error,
    })
}

fn tool_ok(payload: Value) -> Value {
    tool_text_result(payload, false)
}

fn tool_err_result(msg: impl Into<String>) -> Value {
    tool_text_result(Value::String(msg.into()), true)
}

fn next_session_id() -> String {
    let n = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
    let ts = chrono::Utc::now().timestamp_millis();
    format!("af-mcp-{n}-{ts}")
}

fn negotiate_protocol_version(params: Option<&Value>) -> &'static str {
    let requested = params
        .and_then(|p| p.get("protocolVersion"))
        .and_then(|v| v.as_str())
        .unwrap_or(DEFAULT_PROTOCOL_VERSION);
    for &v in &SUPPORTED_PROTOCOL_VERSIONS {
        if requested == v {
            return v;
        }
    }
    DEFAULT_PROTOCOL_VERSION
}

fn resolve_outputs_image_path(outputs_dir: &Path, raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err("Image path cannot be empty".to_string());
    }
    let candidate = Path::new(trimmed);
    if candidate.is_absolute() {
        let root_canon = std::fs::canonicalize(outputs_dir)
            .map_err(|_| "Outputs directory does not exist".to_string())?;
        let target_canon = std::fs::canonicalize(candidate)
            .map_err(|_| format!("Image not found inside outputs directory: {trimmed}"))?;
        if !target_canon.starts_with(&root_canon) || !target_canon.is_file() {
            return Err(format!("Path must reside inside outputs directory: {trimmed}"));
        }
        return Ok(target_canon);
    }
    gallery::resolve_safe_path(outputs_dir, trimmed)
        .map_err(|code| format!("Invalid or missing image path '{trimmed}' ({code})"))
}

fn sanitize_stem(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_end_matches(".png");
    if trimmed.is_empty() || trimmed.len() > 64 {
        return Err("Name must be 1..=64 characters".to_string());
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err("Name may contain only ASCII letters, digits, '_' or '-'".to_string());
    }
    Ok(trimmed.to_string())
}

async fn read_image_file_b64(outputs_dir: &Path, raw_path: &str) -> Result<String, String> {
    let dir = outputs_dir.to_path_buf();
    let path_str = raw_path.to_string();
    tokio::task::spawn_blocking(move || {
        let safe = resolve_outputs_image_path(&dir, &path_str)?;
        let bytes = std::fs::read(&safe).map_err(|e| format!("Failed reading image '{path_str}': {e}"))?;
        Ok(B64.encode(bytes))
    })
    .await
    .map_err(|e| format!("Failed reading image task: {e}"))?
}

fn encode_jpeg_preview_from_bytes(bytes: &[u8], max_dim: u32) -> Result<String, String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("Invalid image data: {e}"))?;
    encode_jpeg_preview_from_image(&img, max_dim)
}

fn encode_jpeg_preview_from_image(img: &DynamicImage, max_dim: u32) -> Result<String, String> {
    let dim = max_dim.clamp(64, 1024);
    let thumb = if img.width() > dim || img.height() > dim {
        img.thumbnail(dim, dim)
    } else {
        img.clone()
    };
    let mut out = Vec::new();
    thumb
        .to_rgb8()
        .write_to(&mut Cursor::new(&mut out), image::ImageFormat::Jpeg)
        .map_err(|e| format!("Failed encoding preview JPEG: {e}"))?;
    Ok(B64.encode(out))
}

async fn preview_blocks_for_paths(
    outputs_dir: &Path,
    paths: &[String],
    max_dim: u32,
) -> Vec<Value> {
    let dir = outputs_dir.to_path_buf();
    let owned_paths = paths.to_vec();
    let encoded = tokio::task::spawn_blocking(move || {
        owned_paths
            .into_iter()
            .filter_map(|p| {
                let safe = resolve_outputs_image_path(&dir, &p).ok()?;
                let bytes = std::fs::read(&safe).ok()?;
                encode_jpeg_preview_from_bytes(&bytes, max_dim).ok()
            })
            .collect::<Vec<_>>()
    })
    .await
    .unwrap_or_default();

    encoded
        .into_iter()
        .map(|data| {
            json!({
                "type": "image",
                "data": data,
                "mimeType": "image/jpeg",
            })
        })
        .collect()
}

async fn preview_blocks_for_job(
    outputs_dir: &Path,
    job: &JobRecord,
    include_preview: bool,
    preview_max_dim: u32,
) -> Vec<Value> {
    if !include_preview || job.status != "done" {
        return Vec::new();
    }
    let Some(res) = job.result.as_ref() else {
        return Vec::new();
    };
    let mut paths: Vec<String> = res
        .get("rel_paths")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|s| s.as_str().map(|x| x.to_string()))
                .collect()
        })
        .unwrap_or_default();
    if paths.is_empty() {
        if let Some(rel) = res.get("rel_path").and_then(|v| v.as_str()) {
            paths.push(rel.to_string());
        } else if let Some(p) = res.get("path").and_then(|v| v.as_str()) {
            paths.push(p.to_string());
        } else if let Some(arr) = res.get("paths").and_then(|v| v.as_array()) {
            paths.extend(arr.iter().filter_map(|s| s.as_str().map(|x| x.to_string())));
        }
    }
    if paths.is_empty() {
        return Vec::new();
    }
    preview_blocks_for_paths(outputs_dir, &paths, preview_max_dim).await
}

fn require_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, ToolError> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ToolError::invalid_params(format!("Missing required string parameter '{key}'")))
}

fn optional_str(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn copy_fields(src: &Value, dst: &mut serde_json::Map<String, Value>, keys: &[&str]) {
    if let Some(obj) = src.as_object() {
        for &k in keys {
            if let Some(v) = obj.get(k) {
                if !v.is_null() {
                    dst.insert(k.to_string(), v.clone());
                }
            }
        }
    }
}

impl McpState {
    async fn call_python(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<Value>,
    ) -> Result<Value, String> {
        let url = format!("{}{}", self.proxy.python_base_url, path);
        let mut req = self.proxy.client.request(method, &url);
        if let Some(json_body) = body {
            req = req.json(&json_body);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("Python XPU worker unreachable ({path}): {e}"))?;
        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| format!("Failed reading Python worker response ({path}): {e}"))?;
        let parsed = serde_json::from_str::<Value>(&text).ok();
        if !status.is_success() {
            let detail = parsed
                .as_ref()
                .and_then(|v| v.get("detail").or_else(|| v.get("error")).and_then(|d| d.as_str()))
                .map(|s| s.to_string())
                .unwrap_or_else(|| text.clone());
            return Err(format!("Python worker returned HTTP {status}: {detail}"));
        }
        Ok(parsed.unwrap_or_else(|| json!({ "raw": text })))
    }

    pub async fn handle_message(&self, msg: Value) -> Option<Value> {
        if let Value::Array(items) = msg {
            if items.is_empty() {
                return Some(jsonrpc_error(Value::Null, -32600, "Invalid Request", None));
            }
            let mut responses = Vec::with_capacity(items.len());
            for item in items {
                if let Some(resp) = self.handle_single(item).await {
                    responses.push(resp);
                }
            }
            if responses.is_empty() {
                return None;
            }
            return Some(Value::Array(responses));
        }
        self.handle_single(msg).await
    }

    async fn handle_single(&self, msg: Value) -> Option<Value> {
        let obj = match msg.as_object() {
            Some(o) => o,
            None => return Some(jsonrpc_error(Value::Null, -32600, "Invalid Request", None)),
        };

        let id = obj.get("id").cloned();
        let valid_version = obj.get("jsonrpc").and_then(|v| v.as_str()) == Some("2.0");
        let method = obj.get("method").and_then(|v| v.as_str());

        let method = match (valid_version, method) {
            (true, Some(m)) if !m.is_empty() => m,
            _ => {
                return Some(jsonrpc_error(
                    id.unwrap_or(Value::Null),
                    -32600,
                    "Invalid Request",
                    None,
                ));
            }
        };

        let Some(req_id) = id else {
            return None;
        };

        let params = obj.get("params");

        let resp = match method {
            "initialize" => {
                let version = negotiate_protocol_version(params);
                jsonrpc_result(
                    req_id,
                    json!({
                        "protocolVersion": version,
                        "capabilities": {
                            "tools": { "listChanged": false },
                            "resources": { "subscribe": false, "listChanged": false },
                            "prompts": { "listChanged": false }
                        },
                        "serverInfo": {
                            "name": "arc-forge",
                            "version": env!("CARGO_PKG_VERSION")
                        },
                        "instructions": "Arc-Forge XPU Image Studio MCP server. Typical flow: get_health -> list_models/list_presets -> plan_vram -> start_generation+wait_for_job (or generate_image) -> create_mask/compare_images/upscale_image -> list_gallery/read_gallery_image. Prefer outputs-relative paths (init_image_path, mask_image_path, image_path) instead of raw base64."
                    }),
                )
            }
            "ping" => jsonrpc_result(req_id, json!({})),
            "tools/list" => jsonrpc_result(req_id, json!({ "tools": tool_definitions() })),
            "tools/call" => self.handle_tools_call(req_id, params).await,
            "resources/list" => jsonrpc_result(req_id, json!({ "resources": static_resources() })),
            "resources/templates/list" => {
                jsonrpc_result(req_id, json!({ "resourceTemplates": resource_templates() }))
            }
            "resources/read" => self.handle_resources_read(req_id, params).await,
            "prompts/list" => jsonrpc_result(req_id, json!({ "prompts": prompt_definitions() })),
            "prompts/get" => handle_prompts_get(req_id, params),
            _ => jsonrpc_error(req_id, -32601, format!("Method not found: {method}"), None),
        };

        Some(resp)
    }

    async fn handle_tools_call(&self, req_id: Value, params: Option<&Value>) -> Value {
        let Some(params_obj) = params.and_then(|v| v.as_object()) else {
            return jsonrpc_error(req_id, -32602, "Invalid params: expected object", None);
        };
        let Some(name) = params_obj.get("name").and_then(|v| v.as_str()) else {
            return jsonrpc_error(req_id, -32602, "Invalid params: missing tool 'name'", None);
        };
        let args = params_obj
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));
        if !args.is_object() {
            return jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be an object", None);
        }

        match self.dispatch_tool(name, &args).await {
            Ok(result) => jsonrpc_result(req_id, result),
            Err(err) if err.invalid_params => jsonrpc_error(req_id, -32602, err.message, None),
            Err(err) => jsonrpc_result(req_id, tool_err_result(err.message)),
        }
    }

    async fn build_generate_payload(&self, args: &Value) -> Result<Value, ToolError> {
        let prompt = require_str(args, "prompt")?;
        let mut payload = serde_json::Map::new();
        payload.insert("prompt".to_string(), Value::String(prompt.to_string()));
        copy_fields(
            args,
            &mut payload,
            &[
                "negative_prompt",
                "model",
                "loras",
                "width",
                "height",
                "steps",
                "cfg_scale",
                "seed",
                "sampler",
                "batch_size",
                "batch_count",
                "vram_profile",
                "compile_unet",
                "tiled_vae",
                "tiled_diffusion",
                "init_image_b64",
                "mask_image_b64",
                "denoising_strength",
                "upscale_factor",
                "hires_upscaler",
                "hires_steps",
                "hires_denoise",
                "moss_layout",
            ],
        );

        if let Some(init_path) = optional_str(args, "init_image_path") {
            let b64 = read_image_file_b64(&self.gallery.outputs_dir, &init_path)
                .await
                .map_err(ToolError::runtime)?;
            payload.insert("init_image_b64".to_string(), Value::String(b64));
        }
        if let Some(mask_path) = optional_str(args, "mask_image_path") {
            let b64 = read_image_file_b64(&self.gallery.outputs_dir, &mask_path)
                .await
                .map_err(ToolError::runtime)?;
            payload.insert("mask_image_b64".to_string(), Value::String(b64));
        }

        Ok(Value::Object(payload))
    }

    async fn build_upscale_payload(&self, args: &Value) -> Result<Value, ToolError> {
        let mut payload = serde_json::Map::new();
        copy_fields(args, &mut payload, &["image_b64", "model", "scale", "tile_size", "overlap"]);

        if let Some(image_path) = optional_str(args, "image_path") {
            let b64 = read_image_file_b64(&self.gallery.outputs_dir, &image_path)
                .await
                .map_err(ToolError::runtime)?;
            payload.insert("image_b64".to_string(), Value::String(b64));
        }

        if !payload
            .get("image_b64")
            .and_then(|v| v.as_str())
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false)
        {
            return Err(ToolError::invalid_params(
                "Provide either 'image_path' (inside outputs) or 'image_b64'",
            ));
        }

        Ok(Value::Object(payload))
    }

    async fn dispatch_tool(&self, name: &str, args: &Value) -> Result<Value, ToolError> {
        match name {
            "get_health" => {
                let worker = self.supervisor.status().await;
                let python = self.call_python(reqwest::Method::GET, "/api/v1/health", None).await;
                let payload = match python {
                    Ok(py) => json!({ "worker": worker, "python": py }),
                    Err(e) => json!({ "worker": worker, "python": Value::Null, "python_error": e }),
                };
                Ok(tool_ok(payload))
            }
            "get_memory" => {
                let data = self
                    .call_python(reqwest::Method::GET, "/api/v1/memory", None)
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(data))
            }
            "plan_vram" => {
                let mut body = serde_json::Map::new();
                copy_fields(args, &mut body, &["model", "arch", "model_size_mb", "width", "height", "profile"]);
                let data = self
                    .call_python(reqwest::Method::POST, "/api/v1/plan", Some(Value::Object(body)))
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(data))
            }
            "list_models" => {
                let data = self
                    .call_python(reqwest::Method::GET, "/api/v1/models", None)
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(data))
            }
            "list_recipes" => {
                let data = self
                    .call_python(reqwest::Method::GET, "/api/v1/recipes", None)
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(data))
            }
            "list_loras" => {
                let data = self
                    .call_python(reqwest::Method::GET, "/api/v1/loras", None)
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(data))
            }
            "list_upscalers" => {
                let data = self
                    .call_python(reqwest::Method::GET, "/api/v1/upscalers", None)
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(data))
            }
            "load_model" => {
                let model = require_str(args, "model")?;
                let compile_unet = args.get("compile_unet").and_then(|v| v.as_bool()).unwrap_or(false);
                let data = self
                    .call_python(
                        reqwest::Method::POST,
                        "/api/v1/models/load",
                        Some(json!({ "model": model, "compile_unet": compile_unet })),
                    )
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(data))
            }
            "unload_model" => {
                let data = self
                    .call_python(reqwest::Method::POST, "/api/v1/models/unload", Some(json!({})))
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(data))
            }
            "download_dependency" => {
                let dep_id = require_str(args, "dependency_id")?;
                let variant = optional_str(args, "variant").unwrap_or_else(|| "q4".to_string());
                let data = self
                    .call_python(
                        reqwest::Method::POST,
                        "/api/v1/models/download",
                        Some(json!({ "dependency_id": dep_id, "variant": variant })),
                    )
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(data))
            }
            "list_dependency_downloads" => {
                let data = self
                    .call_python(reqwest::Method::GET, "/api/v1/models/downloads", None)
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(data))
            }
            "generate_image" => self.tool_generate_image(args).await,
            "upscale_image" => self.tool_upscale_image(args).await,
            "start_generation" => {
                let payload = self.build_generate_payload(args).await?;
                let job = self
                    .jobs
                    .enqueue("generate", "mcp", payload)
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(serde_json::to_value(job).unwrap_or_else(|_| json!({}))))
            }
            "start_upscale" => {
                let payload = self.build_upscale_payload(args).await?;
                let job = self
                    .jobs
                    .enqueue("upscale", "mcp", payload)
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(serde_json::to_value(job).unwrap_or_else(|_| json!({}))))
            }
            "list_jobs" => {
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(40) as usize;
                let jobs = self.jobs.list_jobs(limit).await;
                let queued = jobs.iter().filter(|j| j.status == "queued").count();
                let running = jobs.iter().filter(|j| j.status == "running").count();
                Ok(tool_ok(json!({ "jobs": jobs, "queued": queued, "running": running })))
            }
            "get_job" => {
                let job_id = require_str(args, "job_id")?;
                let include_preview = args.get("include_preview").and_then(|v| v.as_bool()).unwrap_or(true);
                let preview_max_dim = args.get("preview_max_dim").and_then(|v| v.as_u64()).unwrap_or(512) as u32;
                let Some(job) = self.jobs.get_job(job_id).await else {
                    return Err(ToolError::runtime(format!("Job not found: {job_id}")));
                };
                self.job_to_tool_result(&job, include_preview, preview_max_dim).await
            }
            "wait_for_job" => {
                let job_id = require_str(args, "job_id")?;
                let timeout_secs = args
                    .get("timeout_secs")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(30)
                    .clamp(1, 300);
                let include_preview = args.get("include_preview").and_then(|v| v.as_bool()).unwrap_or(true);
                let preview_max_dim = args.get("preview_max_dim").and_then(|v| v.as_u64()).unwrap_or(512) as u32;
                let Some(job) = self
                    .jobs
                    .wait_for_job(job_id, Duration::from_secs(timeout_secs))
                    .await
                else {
                    return Err(ToolError::runtime(format!("Job not found: {job_id}")));
                };
                self.job_to_tool_result(&job, include_preview, preview_max_dim).await
            }
            "cancel_job" => {
                let job_id = require_str(args, "job_id")?;
                let job = self
                    .jobs
                    .cancel_job(job_id)
                    .await
                    .map_err(|(code, msg)| ToolError::runtime(format!("HTTP {code}: {msg}")))?;
                Ok(tool_ok(serde_json::to_value(job).unwrap_or_else(|_| json!({}))))
            }
            "interrupt_generation" => {
                let data = self
                    .call_python(reqwest::Method::POST, "/api/v1/interrupt", Some(json!({})))
                    .await
                    .map_err(ToolError::runtime)?;
                Ok(tool_ok(data))
            }
            "create_mask" => self.tool_create_mask(args).await,
            "compare_images" => self.tool_compare_images(args).await,
            "save_reference_image" => self.tool_save_reference_image(args).await,
            "list_gallery" => {
                let query = optional_str(args, "q").unwrap_or_default();
                let page = args.get("page").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(40) as usize;
                let root = self.gallery.outputs_dir.clone();
                let cache = self.gallery.cache.clone();
                let resp = tokio::task::spawn_blocking(move || {
                    gallery::scan_gallery(&root, Some(&cache), &query, page, limit)
                })
                .await
                .map_err(|e| ToolError::runtime(format!("Gallery scan failed: {e}")))?;
                Ok(tool_ok(serde_json::to_value(resp).unwrap_or_else(|_| json!({}))))
            }
            "read_gallery_image" => self.tool_read_gallery_image(args).await,
            "delete_gallery_image" => {
                let rel_path = require_str(args, "rel_path")?;
                let deleted = gallery::delete_image_file(&self.gallery, rel_path)
                    .await
                    .map_err(|(code, msg)| ToolError::runtime(format!("HTTP {code}: {msg}")))?;
                Ok(tool_ok(json!({ "deleted": deleted })))
            }
            "civitai_search" => {
                let compact = args.get("compact").and_then(|v| v.as_bool()).unwrap_or(true);
                let query = CivitaiModelsQuery {
                    source: optional_str(args, "source"),
                    query: optional_str(args, "query"),
                    types: optional_str(args, "types"),
                    base_models: optional_str(args, "base_models"),
                    tag: optional_str(args, "tag"),
                    sort: optional_str(args, "sort"),
                    page: args.get("page").and_then(|v| v.as_u64()).map(|n| n as u32),
                    cursor: optional_str(args, "cursor"),
                    limit: args.get("limit").and_then(|v| v.as_u64()).map(|n| n as u32),
                    nsfw: optional_str(args, "nsfw"),
                };
                let api_key = optional_str(args, "api_key");
                let mut res = self
                    .civitai
                    .search_models(&query, api_key.as_deref())
                    .await
                    .map_err(|(code, val)| ToolError::runtime(format!("Civitai HTTP {code}: {val}")))?;
                if compact {
                    if let Some(items) = res.get("items").and_then(|v| v.as_array()).cloned() {
                        res["items"] = Value::Array(civitai::compact_civitai_items(&items));
                    }
                }
                Ok(tool_ok(res))
            }
            "civitai_get_model" => {
                let model_id = args
                    .get("model_id")
                    .and_then(|v| v.as_u64())
                    .filter(|&v| v > 0)
                    .ok_or_else(|| ToolError::invalid_params("Missing or invalid positive integer 'model_id'"))?;
                let compact = args.get("compact").and_then(|v| v.as_bool()).unwrap_or(true);
                let source = optional_str(args, "source");
                let api_key = optional_str(args, "api_key");
                let res = self
                    .civitai
                    .get_model(model_id, source.as_deref(), api_key.as_deref(), compact)
                    .await
                    .map_err(|(code, val)| ToolError::runtime(format!("Civitai HTTP {code}: {val}")))?;
                Ok(tool_ok(res))
            }
            "civitai_download" => {
                let version_id = args
                    .get("version_id")
                    .and_then(|v| v.as_u64())
                    .filter(|&v| v > 0)
                    .ok_or_else(|| ToolError::invalid_params("Missing or invalid positive integer 'version_id'"))?;
                let filename = require_str(args, "filename")?.to_string();
                let req = CivitaiDownloadReq {
                    source: optional_str(args, "source"),
                    version_id,
                    filename,
                    model_type: optional_str(args, "model_type"),
                    download_url: optional_str(args, "download_url"),
                    api_key: optional_str(args, "api_key"),
                    overwrite: args.get("overwrite").and_then(|v| v.as_bool()),
                };
                let job = self
                    .civitai
                    .start_download(req)
                    .await
                    .map_err(|(code, val)| ToolError::runtime(format!("Civitai HTTP {code}: {val}")))?;
                Ok(tool_ok(serde_json::to_value(job).unwrap_or_else(|_| json!({}))))
            }
            "civitai_downloads" => {
                let items = self.civitai.list_downloads().await;
                Ok(tool_ok(json!({ "downloads": items })))
            }
            "civitai_cancel_download" => {
                let job_id = require_str(args, "job_id")?;
                let job = self
                    .civitai
                    .cancel_download(job_id)
                    .await
                    .map_err(|(code, val)| ToolError::runtime(format!("Civitai HTTP {code}: {val}")))?;
                Ok(tool_ok(serde_json::to_value(job).unwrap_or_else(|_| json!({}))))
            }
            "hf_search" => {
                let q = HfSearchQuery {
                    search: optional_str(args, "search"),
                    filter: optional_str(args, "filter"),
                    sort: optional_str(args, "sort"),
                    limit: args.get("limit").and_then(|v| v.as_u64()).map(|n| n as u32),
                };
                let token = optional_str(args, "token");
                let res = self
                    .hf
                    .search_models(&q, token.as_deref())
                    .await
                    .map_err(|(code, val)| ToolError::runtime(format!("HuggingFace HTTP {code}: {val}")))?;
                Ok(tool_ok(res))
            }
            "hf_list_files" => {
                let repo_id = require_str(args, "repo_id")?;
                let revision = optional_str(args, "revision");
                let token = optional_str(args, "token");
                let res = self
                    .hf
                    .list_files(repo_id, revision.as_deref(), token.as_deref())
                    .await
                    .map_err(|(code, val)| ToolError::runtime(format!("HuggingFace HTTP {code}: {val}")))?;
                Ok(tool_ok(res))
            }
            "hf_download" => {
                let repo_id = require_str(args, "repo_id")?.to_string();
                let file_path = require_str(args, "file_path")?.to_string();
                let req = HfDownloadReq {
                    repo_id,
                    file_path,
                    revision: optional_str(args, "revision"),
                    model_type: optional_str(args, "model_type"),
                    token: optional_str(args, "token"),
                    overwrite: args.get("overwrite").and_then(|v| v.as_bool()),
                };
                let job = self
                    .hf
                    .start_download(req)
                    .await
                    .map_err(|(code, val)| ToolError::runtime(format!("HuggingFace HTTP {code}: {val}")))?;
                Ok(tool_ok(serde_json::to_value(job).unwrap_or_else(|_| json!({}))))
            }
            "hf_downloads" => {
                let items = self.hf.list_downloads().await;
                Ok(tool_ok(json!({ "downloads": items })))
            }
            "hf_cancel_download" => {
                let job_id = require_str(args, "job_id")?;
                let job = self
                    .hf
                    .cancel_download(job_id)
                    .await
                    .map_err(|(code, val)| ToolError::runtime(format!("HuggingFace HTTP {code}: {val}")))?;
                Ok(tool_ok(serde_json::to_value(job).unwrap_or_else(|_| json!({}))))
            }
            "list_presets" => {
                let presets = self.presets.list().await;
                Ok(tool_ok(json!({ "presets": presets })))
            }
            "save_preset" => {
                let mut cloned = args.clone();
                if let Some(obj) = cloned.as_object_mut() {
                    obj.remove("builtin");
                }
                let preset: Preset = serde_json::from_value(cloned)
                    .map_err(|e| ToolError::invalid_params(format!("Invalid preset object: {e}")))?;
                let saved = self
                    .presets
                    .save(preset)
                    .await
                    .map_err(|(code, msg)| ToolError::runtime(format!("HTTP {code}: {msg}")))?;
                Ok(tool_ok(serde_json::to_value(saved).unwrap_or_else(|_| json!({}))))
            }
            "delete_preset" => {
                let name = require_str(args, "name")?;
                let deleted = self
                    .presets
                    .delete(name)
                    .await
                    .map_err(|(code, msg)| ToolError::runtime(format!("HTTP {code}: {msg}")))?;
                Ok(tool_ok(json!({ "deleted": deleted })))
            }
            "run_preset" => self.tool_run_preset(args).await,
            "worker_status" => {
                let st = self.supervisor.status().await;
                Ok(tool_ok(serde_json::to_value(st).unwrap_or_else(|_| json!({}))))
            }
            "worker_restart" => {
                let st = self.supervisor.restart().await;
                Ok(tool_ok(serde_json::to_value(st).unwrap_or_else(|_| json!({}))))
            }
            other => Err(ToolError::invalid_params(format!("Unknown tool: {other}"))),
        }
    }

    async fn job_to_tool_result(
        &self,
        job: &JobRecord,
        include_preview: bool,
        preview_max_dim: u32,
    ) -> Result<Value, ToolError> {
        let summary_text = serde_json::to_string_pretty(job).unwrap_or_else(|_| "{}".to_string());
        let mut content = vec![json!({ "type": "text", "text": summary_text })];
        content.extend(
            preview_blocks_for_job(&self.gallery.outputs_dir, job, include_preview, preview_max_dim).await,
        );
        Ok(json!({
            "content": content,
            "isError": job.status == "error",
        }))
    }

    async fn tool_generate_image(&self, args: &Value) -> Result<Value, ToolError> {
        let payload = self.build_generate_payload(args).await?;
        let include_preview = args.get("include_preview").and_then(|v| v.as_bool()).unwrap_or(true);
        let preview_max_dim = args.get("preview_max_dim").and_then(|v| v.as_u64()).unwrap_or(512) as u32;

        let job = self
            .jobs
            .run_and_wait("generate", "mcp", payload)
            .await
            .map_err(ToolError::runtime)?;

        let mut summary = job.result.clone().unwrap_or_else(|| json!({}));
        if let Some(obj) = summary.as_object_mut() {
            obj.insert("job_id".to_string(), Value::String(job.id.clone()));
        }
        let summary_text = serde_json::to_string_pretty(&summary).unwrap_or_else(|_| summary.to_string());
        let mut content = vec![json!({ "type": "text", "text": summary_text })];
        content.extend(
            preview_blocks_for_job(&self.gallery.outputs_dir, &job, include_preview, preview_max_dim).await,
        );

        Ok(json!({
            "content": content,
            "isError": false,
        }))
    }

    async fn tool_upscale_image(&self, args: &Value) -> Result<Value, ToolError> {
        let payload = self.build_upscale_payload(args).await?;
        let include_preview = args.get("include_preview").and_then(|v| v.as_bool()).unwrap_or(true);
        let preview_max_dim = args.get("preview_max_dim").and_then(|v| v.as_u64()).unwrap_or(512) as u32;

        let job = self
            .jobs
            .run_and_wait("upscale", "mcp", payload)
            .await
            .map_err(ToolError::runtime)?;

        let mut summary = job.result.clone().unwrap_or_else(|| json!({}));
        if let Some(obj) = summary.as_object_mut() {
            obj.insert("job_id".to_string(), Value::String(job.id.clone()));
        }
        let summary_text = serde_json::to_string_pretty(&summary).unwrap_or_else(|_| summary.to_string());
        let mut content = vec![json!({ "type": "text", "text": summary_text })];
        content.extend(
            preview_blocks_for_job(&self.gallery.outputs_dir, &job, include_preview, preview_max_dim).await,
        );

        Ok(json!({
            "content": content,
            "isError": false,
        }))
    }

    async fn tool_run_preset(&self, args: &Value) -> Result<Value, ToolError> {
        let name = require_str(args, "name")?;
        let prompt = require_str(args, "prompt")?;
        let Some(preset) = self.presets.get(name).await else {
            return Err(ToolError::runtime(format!("Preset not found: {name}")));
        };

        let mut gen_args = serde_json::Map::new();
        let final_prompt = [
            preset.prompt_prefix.trim(),
            prompt.trim(),
            preset.prompt_suffix.trim(),
        ]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(", ");
        gen_args.insert("prompt".to_string(), Value::String(final_prompt));
        if let Some(m) = preset.model {
            gen_args.insert("model".to_string(), Value::String(m));
        }
        if !preset.loras.is_empty() {
            gen_args.insert("loras".to_string(), Value::Array(preset.loras));
        }
        gen_args.insert("width".to_string(), json!(preset.width));
        gen_args.insert("height".to_string(), json!(preset.height));
        gen_args.insert("steps".to_string(), json!(preset.steps));
        gen_args.insert("cfg_scale".to_string(), json!(preset.cfg_scale));
        gen_args.insert("sampler".to_string(), json!(preset.sampler));
        gen_args.insert("vram_profile".to_string(), json!(preset.vram_profile));

        let replace_neg = args
            .get("replace_negative")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let extra_neg = args
            .get("negative_prompt")
            .and_then(|v| v.as_str())
            .map(|s| s.trim())
            .unwrap_or("");
        let final_neg = if replace_neg {
            extra_neg.to_string()
        } else {
            [preset.negative_prompt.trim(), extra_neg]
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(", ")
        };
        gen_args.insert("negative_prompt".to_string(), json!(final_neg));

        if preset.upscale_factor > 1.01 {
            gen_args.insert("upscale_factor".to_string(), json!(preset.upscale_factor));
            if let Some(up) = preset.hires_upscaler {
                gen_args.insert("hires_upscaler".to_string(), json!(up));
            }
            gen_args.insert("hires_steps".to_string(), json!(preset.hires_steps));
            gen_args.insert("hires_denoise".to_string(), json!(preset.hires_denoise));
        }

        // Apply any explicit overrides from args
        copy_fields(
            args,
            &mut gen_args,
            &[
                "model",
                "loras",
                "width",
                "height",
                "steps",
                "cfg_scale",
                "seed",
                "sampler",
                "batch_size",
                "batch_count",
                "vram_profile",
                "compile_unet",
                "tiled_vae",
                "tiled_diffusion",
                "init_image_path",
                "mask_image_path",
                "init_image_b64",
                "mask_image_b64",
                "denoising_strength",
                "upscale_factor",
                "hires_upscaler",
                "hires_steps",
                "hires_denoise",
                "moss_layout",
                "include_preview",
                "preview_max_dim",
            ],
        );

        let merged = Value::Object(gen_args);
        if args.get("async_mode").and_then(|v| v.as_bool()).unwrap_or(false) {
            let payload = self.build_generate_payload(&merged).await?;
            let job = self
                .jobs
                .enqueue("generate", "mcp", payload)
                .await
                .map_err(ToolError::runtime)?;
            return Ok(tool_ok(serde_json::to_value(job).unwrap_or_else(|_| json!({}))));
        }

        self.tool_generate_image(&merged).await
    }

    async fn tool_create_mask(&self, args: &Value) -> Result<Value, ToolError> {
        let shapes = args
            .get("shapes")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty())
            .ok_or_else(|| ToolError::invalid_params("Missing non-empty 'shapes' array"))?
            .clone();

        let match_image_path = optional_str(args, "match_image_path");
        let arg_w = args.get("width").and_then(|v| v.as_u64()).map(|v| v as u32);
        let arg_h = args.get("height").and_then(|v| v.as_u64()).map(|v| v as u32);
        let invert = args.get("invert").and_then(|v| v.as_bool()).unwrap_or(false);
        let feather_px = args.get("feather_px").and_then(|v| v.as_u64()).unwrap_or(0).clamp(0, 64) as u32;
        let include_preview = args.get("include_preview").and_then(|v| v.as_bool()).unwrap_or(true);
        let stem = match optional_str(args, "name") {
            Some(n) => sanitize_stem(&n).map_err(ToolError::invalid_params)?,
            None => format!("mask_{}", chrono::Utc::now().timestamp_millis()),
        };

        let outputs_dir = self.gallery.outputs_dir.clone();
        let (rel_path, w, h, preview_b64) = tokio::task::spawn_blocking(move || -> Result<(String, u32, u32, Option<String>), String> {
            let (w, h) = if let Some(ref mp) = match_image_path {
                let safe = resolve_outputs_image_path(&outputs_dir, mp)?;
                image::image_dimensions(&safe).map_err(|e| format!("Cannot read image dimensions: {e}"))?
            } else {
                (
                    arg_w.unwrap_or(1024).clamp(64, 8192),
                    arg_h.unwrap_or(1024).clamp(64, 8192),
                )
            };

            let bg_val: u8 = if invert { 255 } else { 0 };
            let fg_val: u8 = if invert { 0 } else { 255 };
            let mut gray: ImageBuffer<Luma<u8>, Vec<u8>> = ImageBuffer::from_pixel(w, h, Luma([bg_val]));

            for shape in &shapes {
                let kind = shape.get("kind").and_then(|v| v.as_str()).unwrap_or("rect");
                let bbox = shape
                    .get("bbox")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "Each shape requires a 'bbox' [x1, y1, x2, y2]".to_string())?;
                if bbox.len() != 4 {
                    return Err("Shape 'bbox' must have exactly 4 numbers".to_string());
                }
                let x1 = bbox[0].as_f64().unwrap_or(0.0).clamp(0.0, 1.0);
                let y1 = bbox[1].as_f64().unwrap_or(0.0).clamp(0.0, 1.0);
                let x2 = bbox[2].as_f64().unwrap_or(1.0).clamp(0.0, 1.0);
                let y2 = bbox[3].as_f64().unwrap_or(1.0).clamp(0.0, 1.0);
                let (nx1, nx2) = if x1 <= x2 { (x1, x2) } else { (x2, x1) };
                let (ny1, ny2) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };

                let px1 = ((nx1 * w as f64).floor() as u32).min(w);
                let px2 = ((nx2 * w as f64).ceil() as u32).min(w);
                let py1 = ((ny1 * h as f64).floor() as u32).min(h);
                let py2 = ((ny2 * h as f64).ceil() as u32).min(h);

                if kind == "ellipse" {
                    let cx = ((nx1 + nx2) * 0.5) * w as f64;
                    let cy = ((ny1 + ny2) * 0.5) * h as f64;
                    let rx = (((nx2 - nx1) * 0.5) * w as f64).max(1.0);
                    let ry = (((ny2 - ny1) * 0.5) * h as f64).max(1.0);
                    for py in py1..py2 {
                        for px in px1..px2 {
                            let dx = (px as f64 + 0.5 - cx) / rx;
                            let dy = (py as f64 + 0.5 - cy) / ry;
                            if dx * dx + dy * dy <= 1.0 {
                                gray.put_pixel(px, py, Luma([fg_val]));
                            }
                        }
                    }
                } else {
                    for py in py1..py2 {
                        for px in px1..px2 {
                            gray.put_pixel(px, py, Luma([fg_val]));
                        }
                    }
                }
            }

            let final_gray = if feather_px > 0 {
                DynamicImage::ImageLuma8(gray).blur(feather_px as f32).to_luma8()
            } else {
                gray
            };

            let masks_dir = outputs_dir.join(".masks");
            std::fs::create_dir_all(&masks_dir).map_err(|e| format!("Failed creating .masks dir: {e}"))?;
            let filename = format!("{stem}.png");
            let dest = masks_dir.join(&filename);
            final_gray
                .save_with_format(&dest, image::ImageFormat::Png)
                .map_err(|e| format!("Failed saving mask PNG: {e}"))?;

            let preview = if include_preview {
                Some(encode_jpeg_preview_from_image(&DynamicImage::ImageLuma8(final_gray), 512)?)
            } else {
                None
            };
            Ok((format!(".masks/{filename}"), w, h, preview))
        })
        .await
        .map_err(|e| ToolError::runtime(format!("Mask task failed: {e}")))?
        .map_err(ToolError::runtime)?;

        let summary = serde_json::to_string_pretty(&json!({
            "rel_path": rel_path,
            "width": w,
            "height": h,
            "invert": invert,
            "feather_px": feather_px,
        }))
        .unwrap_or_default();

        let mut content = vec![json!({ "type": "text", "text": summary })];
        if let Some(data) = preview_b64 {
            content.push(json!({ "type": "image", "data": data, "mimeType": "image/jpeg" }));
        }
        Ok(json!({ "content": content, "isError": false }))
    }

    async fn tool_compare_images(&self, args: &Value) -> Result<Value, ToolError> {
        let rel_paths: Vec<String> = args
            .get("rel_paths")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        if rel_paths.len() < 2 || rel_paths.len() > 9 {
            return Err(ToolError::invalid_params(
                "'rel_paths' must contain between 2 and 9 gallery image paths",
            ));
        }

        let cols_opt = args.get("cols").and_then(|v| v.as_u64()).map(|c| c.clamp(1, 4) as u32);
        let tile_size = args.get("tile_size").and_then(|v| v.as_u64()).unwrap_or(384).clamp(128, 768) as u32;
        let save = args.get("save").and_then(|v| v.as_bool()).unwrap_or(false);
        let outputs_dir = self.gallery.outputs_dir.clone();

        let (grid_w, grid_h, saved_rel, items_meta, preview_b64) = tokio::task::spawn_blocking(
            move || -> Result<(u32, u32, Option<String>, Vec<Value>, String), String> {
                let mut loaded = Vec::with_capacity(rel_paths.len());
                let mut meta_list = Vec::with_capacity(rel_paths.len());
                for (idx, rp) in rel_paths.iter().enumerate() {
                    let safe = resolve_outputs_image_path(&outputs_dir, rp)?;
                    let img = image::open(&safe).map_err(|e| format!("Failed opening '{rp}': {e}"))?;
                    let (params, meta) = gallery::extract_png_metadata(&safe);
                    let seed = meta.as_ref().and_then(|m| m.get("seed")).cloned().unwrap_or(Value::Null);
                    meta_list.push(json!({
                        "index": idx + 1,
                        "rel_path": rp,
                        "width": img.width(),
                        "height": img.height(),
                        "seed": seed,
                        "parameters": params,
                    }));
                    loaded.push(img);
                }

                let n = loaded.len() as u32;
                let cols = cols_opt.unwrap_or_else(|| if n <= 2 { 2 } else if n <= 4 { 2 } else { 3 });
                let rows = n.div_ceil(cols);
                let gap = 12u32;
                let gw = cols * tile_size + (cols + 1) * gap;
                let gh = rows * tile_size + (rows + 1) * gap;
                let mut canvas: RgbImage = ImageBuffer::from_pixel(gw, gh, Rgb([14, 15, 18]));

                for (idx, img) in loaded.into_iter().enumerate() {
                    let idx_u = idx as u32;
                    let col = idx_u % cols;
                    let row = idx_u / cols;
                    let thumb = img.thumbnail(tile_size, tile_size).to_rgb8();
                    let cell_x = gap + col * (tile_size + gap) + (tile_size - thumb.width()) / 2;
                    let cell_y = gap + row * (tile_size + gap) + (tile_size - thumb.height()) / 2;
                    image::imageops::overlay(&mut canvas, &thumb, cell_x as i64, cell_y as i64);
                }

                let dyn_canvas = DynamicImage::ImageRgb8(canvas);
                let saved_rel = if save {
                    let cmp_dir = outputs_dir.join("comparisons");
                    std::fs::create_dir_all(&cmp_dir)
                        .map_err(|e| format!("Failed creating comparisons dir: {e}"))?;
                    let fname = format!("compare_{}.png", chrono::Utc::now().timestamp_millis());
                    let dest = cmp_dir.join(&fname);
                    dyn_canvas
                        .save_with_format(&dest, image::ImageFormat::Png)
                        .map_err(|e| format!("Failed saving comparison grid: {e}"))?;
                    Some(format!("comparisons/{fname}"))
                } else {
                    None
                };

                let preview = encode_jpeg_preview_from_image(&dyn_canvas, 1024)?;
                Ok((gw, gh, saved_rel, meta_list, preview))
            },
        )
        .await
        .map_err(|e| ToolError::runtime(format!("Compare task failed: {e}")))?
        .map_err(ToolError::runtime)?;

        let summary = serde_json::to_string_pretty(&json!({
            "width": grid_w,
            "height": grid_h,
            "saved_rel_path": saved_rel,
            "items": items_meta,
        }))
        .unwrap_or_default();

        Ok(json!({
            "content": [
                { "type": "text", "text": summary },
                { "type": "image", "data": preview_b64, "mimeType": "image/jpeg" }
            ],
            "isError": false,
        }))
    }

    async fn tool_save_reference_image(&self, args: &Value) -> Result<Value, ToolError> {
        let raw_b64 = require_str(args, "image_b64")?;
        let trimmed_b64 = raw_b64
            .split_once(",")
            .map(|(_, rest)| rest)
            .unwrap_or(raw_b64);
        let bytes = B64
            .decode(trimmed_b64.trim())
            .map_err(|e| ToolError::invalid_params(format!("Invalid base64 image: {e}")))?;
        let stem = match optional_str(args, "name") {
            Some(n) => sanitize_stem(&n).map_err(ToolError::invalid_params)?,
            None => format!("ref_{}", chrono::Utc::now().timestamp_millis()),
        };

        let outputs_dir = self.gallery.outputs_dir.clone();
        let (rel_path, w, h) = tokio::task::spawn_blocking(move || -> Result<(String, u32, u32), String> {
            let img = image::load_from_memory(&bytes).map_err(|e| format!("Invalid image data: {e}"))?;
            let (w, h) = img.dimensions();
            let refs_dir = outputs_dir.join(".refs");
            std::fs::create_dir_all(&refs_dir).map_err(|e| format!("Failed creating .refs dir: {e}"))?;
            let fname = format!("{stem}.png");
            let dest = refs_dir.join(&fname);
            img.save_with_format(&dest, image::ImageFormat::Png)
                .map_err(|e| format!("Failed saving reference PNG: {e}"))?;
            Ok((format!(".refs/{fname}"), w, h))
        })
        .await
        .map_err(|e| ToolError::runtime(format!("Save reference failed: {e}")))?
        .map_err(ToolError::runtime)?;

        Ok(tool_ok(json!({
            "rel_path": rel_path,
            "width": w,
            "height": h,
        })))
    }

    async fn tool_read_gallery_image(&self, args: &Value) -> Result<Value, ToolError> {
        let rel_path = require_str(args, "rel_path")?.to_string();
        let mode = optional_str(args, "mode").unwrap_or_else(|| "preview".to_string());
        if !matches!(
            mode.as_str(),
            "preview" | "thumbnail" | "full" | "metadata_only"
        ) {
            return Err(ToolError::invalid_params(format!(
                "Invalid mode '{mode}': expected preview, thumbnail, full, or metadata_only"
            )));
        }

        let outputs_dir = self.gallery.outputs_dir.clone();
        let rel_clone = rel_path.clone();
        let mode_clone = mode.clone();

        let (meta_json, image_block) = tokio::task::spawn_blocking(move || -> Result<(Value, Option<(String, String)>), String> {
            let safe = gallery::resolve_safe_path(&outputs_dir, &rel_clone)
                .map_err(|code| format!("Invalid or missing gallery image '{rel_clone}' ({code})"))?;
            let (parameters, meta) = if safe
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.eq_ignore_ascii_case("png"))
                .unwrap_or(false)
            {
                gallery::extract_png_metadata(&safe)
            } else {
                (None, None)
            };
            let size_bytes = std::fs::metadata(&safe).map(|m| m.len()).unwrap_or(0);
            let info = json!({
                "rel_path": rel_clone,
                "path": safe.to_string_lossy(),
                "size_bytes": size_bytes,
                "mode": mode_clone,
                "parameters": parameters,
                "meta": meta,
            });

            let img_opt = match mode_clone.as_str() {
                "metadata_only" => None,
                "thumbnail" => {
                    let thumb = gallery::get_or_create_thumbnail(&outputs_dir, &safe, &rel_clone)
                        .unwrap_or_else(|| safe.clone());
                    let bytes = std::fs::read(&thumb).map_err(|e| format!("Read failed: {e}"))?;
                    let mime = mime_guess::from_path(&thumb).first_or_octet_stream().to_string();
                    Some((B64.encode(bytes), mime))
                }
                "full" => {
                    let bytes = std::fs::read(&safe).map_err(|e| format!("Read failed: {e}"))?;
                    let mime = mime_guess::from_path(&safe).first_or_octet_stream().to_string();
                    Some((B64.encode(bytes), mime))
                }
                _ => {
                    let bytes = std::fs::read(&safe).map_err(|e| format!("Read failed: {e}"))?;
                    let preview_b64 = encode_jpeg_preview_from_bytes(&bytes, 512)?;
                    Some((preview_b64, "image/jpeg".to_string()))
                }
            };

            Ok((info, img_opt))
        })
        .await
        .map_err(|e| ToolError::runtime(format!("Gallery read failed: {e}")))?
        .map_err(ToolError::runtime)?;

        let summary_text =
            serde_json::to_string_pretty(&meta_json).unwrap_or_else(|_| meta_json.to_string());
        let mut content = vec![json!({ "type": "text", "text": summary_text })];
        if let Some((data, mime)) = image_block {
            content.push(json!({
                "type": "image",
                "data": data,
                "mimeType": mime,
            }));
        }

        Ok(json!({
            "content": content,
            "isError": false,
        }))
    }

    async fn handle_resources_read(&self, req_id: Value, params: Option<&Value>) -> Value {
        let Some(uri) = params.and_then(|p| p.get("uri")).and_then(|v| v.as_str()) else {
            return jsonrpc_error(req_id, -32602, "Invalid params: missing resource 'uri'", None);
        };

        let res: Result<Value, (i64, String)> = match uri {
            "arcforge://status" => {
                let worker = self.supervisor.status().await;
                let python = self.call_python(reqwest::Method::GET, "/api/v1/health", None).await.ok();
                let mem = self.call_python(reqwest::Method::GET, "/api/v1/memory", None).await.ok();
                Ok(json!({
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": serde_json::to_string_pretty(&json!({
                            "worker": worker,
                            "health": python,
                            "memory": mem,
                        })).unwrap_or_default(),
                    }]
                }))
            }
            "arcforge://models" => self.read_python_json_resource(uri, "/api/v1/models").await,
            "arcforge://loras" => self.read_python_json_resource(uri, "/api/v1/loras").await,
            "arcforge://upscalers" => self.read_python_json_resource(uri, "/api/v1/upscalers").await,
            "arcforge://recipes" => self.read_python_json_resource(uri, "/api/v1/recipes").await,
            "arcforge://jobs" => {
                let jobs = self.jobs.list_jobs(50).await;
                Ok(json!({
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": serde_json::to_string_pretty(&json!({ "jobs": jobs })).unwrap_or_default(),
                    }]
                }))
            }
            "arcforge://presets" => {
                let presets = self.presets.list().await;
                Ok(json!({
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": serde_json::to_string_pretty(&json!({ "presets": presets })).unwrap_or_default(),
                    }]
                }))
            }
            "arcforge://gallery" => {
                let root = self.gallery.outputs_dir.clone();
                let cache = self.gallery.cache.clone();
                let resp = tokio::task::spawn_blocking(move || {
                    gallery::scan_gallery(&root, Some(&cache), "", 1, 60)
                })
                .await
                .map_err(|e| (-32603, format!("Gallery scan failed: {e}")));
                match resp {
                    Ok(g) => Ok(json!({
                        "contents": [{
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": serde_json::to_string_pretty(&g).unwrap_or_default(),
                        }]
                    })),
                    Err(e) => Err(e),
                }
            }
            _ if uri.starts_with("arcforge://gallery/thumb/") => {
                let rel = &uri["arcforge://gallery/thumb/".len()..];
                self.read_gallery_blob_resource(uri, rel, true).await
            }
            _ if uri.starts_with("arcforge://gallery/meta/") => {
                let rel = &uri["arcforge://gallery/meta/".len()..];
                self.read_gallery_meta_resource(uri, rel).await
            }
            _ if uri.starts_with("arcforge://gallery/") => {
                let rel = &uri["arcforge://gallery/".len()..];
                self.read_gallery_blob_resource(uri, rel, false).await
            }
            _ => Err((-32002, format!("Resource not found: {uri}"))),
        };

        match res {
            Ok(payload) => jsonrpc_result(req_id, payload),
            Err((code, msg)) => jsonrpc_error(req_id, code, msg, None),
        }
    }

    async fn read_python_json_resource(&self, uri: &str, path: &str) -> Result<Value, (i64, String)> {
        let data = self
            .call_python(reqwest::Method::GET, path, None)
            .await
            .map_err(|e| (-32603, e))?;
        Ok(json!({
            "contents": [{
                "uri": uri,
                "mimeType": "application/json",
                "text": serde_json::to_string_pretty(&data).unwrap_or_default(),
            }]
        }))
    }

    async fn read_gallery_meta_resource(&self, uri: &str, rel_path: &str) -> Result<Value, (i64, String)> {
        let outputs_dir = self.gallery.outputs_dir.clone();
        let rel = rel_path.to_string();
        let meta_val = tokio::task::spawn_blocking(move || -> Result<Value, (i64, String)> {
            let safe = gallery::resolve_safe_path(&outputs_dir, &rel)
                .map_err(|code| (-32002, format!("Gallery item not found '{rel}' ({code})")))?;
            let (parameters, meta) = gallery::extract_png_metadata(&safe);
            let size_bytes = std::fs::metadata(&safe).map(|m| m.len()).unwrap_or(0);
            Ok(json!({
                "rel_path": rel,
                "size_bytes": size_bytes,
                "parameters": parameters,
                "meta": meta,
            }))
        })
        .await
        .map_err(|e| (-32603, format!("Gallery metadata task failed: {e}")))??;

        Ok(json!({
            "contents": [{
                "uri": uri,
                "mimeType": "application/json",
                "text": serde_json::to_string_pretty(&meta_val).unwrap_or_default(),
            }]
        }))
    }

    async fn read_gallery_blob_resource(
        &self,
        uri: &str,
        rel_path: &str,
        thumbnail: bool,
    ) -> Result<Value, (i64, String)> {
        let outputs_dir = self.gallery.outputs_dir.clone();
        let rel = rel_path.to_string();
        let (blob, mime) = tokio::task::spawn_blocking(move || -> Result<(String, String), (i64, String)> {
            let safe = gallery::resolve_safe_path(&outputs_dir, &rel)
                .map_err(|code| (-32002, format!("Gallery item not found '{rel}' ({code})")))?;
            let target = if thumbnail {
                gallery::get_or_create_thumbnail(&outputs_dir, &safe, &rel).unwrap_or(safe)
            } else {
                safe
            };
            let bytes = std::fs::read(&target).map_err(|e| (-32603, format!("Read failed: {e}")))?;
            let mime = mime_guess::from_path(&target).first_or_octet_stream().to_string();
            Ok((B64.encode(bytes), mime))
        })
        .await
        .map_err(|e| (-32603, format!("Gallery read task failed: {e}")))??;

        Ok(json!({
            "contents": [{
                "uri": uri,
                "mimeType": mime,
                "blob": blob,
            }]
        }))
    }
}

fn handle_prompts_get(req_id: Value, params: Option<&Value>) -> Value {
    let Some(params_obj) = params.and_then(|v| v.as_object()) else {
        return jsonrpc_error(req_id, -32602, "Invalid params: expected object", None);
    };
    let Some(name) = params_obj.get("name").and_then(|v| v.as_str()) else {
        return jsonrpc_error(req_id, -32602, "Invalid params: missing prompt 'name'", None);
    };
    let args = params_obj.get("arguments");

    match name {
        "generate_and_refine" => {
            let goal = args
                .and_then(|a| a.get("goal"))
                .and_then(|v| v.as_str())
                .unwrap_or("an editorial illustration");
            let model = args
                .and_then(|a| a.get("model"))
                .and_then(|v| v.as_str())
                .unwrap_or("auto");
            jsonrpc_result(
                req_id,
                json!({
                    "description": "Generate an image, inspect the preview, and refine via seed or upscale.",
                    "messages": [{
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": format!(
                                "Use Arc-Forge MCP tools to create '{goal}' (preferred model: {model}). \
                                1) Call get_health and list_models (or list_presets). \
                                2) Call plan_vram for the target resolution. \
                                3) Use start_generation + wait_for_job (or generate_image for fast runs) and inspect the preview. \
                                4) Iterate with compare_images, fixed seed, or img2img (init_image_path using rel_paths[0]); optionally upscale_image."
                            )
                        }
                    }]
                }),
            )
        }
        "inpaint_region" => {
            let rel_path = args
                .and_then(|a| a.get("rel_path"))
                .and_then(|v| v.as_str())
                .unwrap_or("<rel_path>");
            let edit_prompt = args
                .and_then(|a| a.get("edit_prompt"))
                .and_then(|v| v.as_str())
                .unwrap_or("<describe desired edit>");
            jsonrpc_result(
                req_id,
                json!({
                    "description": "Inpaint a masked region of an existing gallery image.",
                    "messages": [{
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": format!(
                                "Inpaint '{rel_path}' to apply '{edit_prompt}'. \
                                1) Inspect it via read_gallery_image(rel_path='{rel_path}', mode='preview'). \
                                2) Call create_mask(match_image_path='{rel_path}', shapes=[...], feather_px=12) to produce mask_image_path. \
                                3) Call generate_image with init_image_path='{rel_path}', mask_image_path=<returned rel_path>, prompt='{edit_prompt}', and denoising_strength around 0.65-0.85."
                            )
                        }
                    }]
                }),
            )
        }
        "vram_safe_4k" => {
            let prompt = args
                .and_then(|a| a.get("prompt"))
                .and_then(|v| v.as_str())
                .unwrap_or("<scene description>");
            jsonrpc_result(
                req_id,
                json!({
                    "description": "Generate a high-resolution 2K/4K image safely within Intel Arc 8GB-12GB VRAM.",
                    "messages": [{
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": format!(
                                "Generate a 2K/4K render for '{prompt}' safely on Intel Arc XPU: \
                                1) Call get_memory and list_upscalers. \
                                2) Call run_preset(name='arc_4k_hires', prompt='{prompt}', async_mode=true) or start_generation + wait_for_job, then upscale_image if needed."
                            )
                        }
                    }]
                }),
            )
        }
        _ => jsonrpc_error(req_id, -32602, format!("Unknown prompt: {name}"), None),
    }
}

fn ann(read_only: bool, destructive: bool, idempotent: bool, open_world: bool) -> Value {
    json!({
        "readOnlyHint": read_only,
        "destructiveHint": destructive,
        "idempotentHint": idempotent,
        "openWorldHint": open_world,
    })
}

fn tool_def(name: &str, description: &str, input_schema: Value, annotations: Value) -> Value {
    json!({
        "name": name,
        "description": description,
        "inputSchema": input_schema,
        "annotations": annotations,
    })
}

fn generate_properties() -> Value {
    json!({
        "prompt": { "type": "string" },
        "negative_prompt": { "type": "string", "default": "" },
        "model": { "type": "string", "description": "Optional checkpoint name; uses active model if omitted." },
        "loras": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "weight": { "type": "number", "default": 1.0 }
                },
                "required": ["name"]
            }
        },
        "width": { "type": "integer", "minimum": 64, "default": 1024 },
        "height": { "type": "integer", "minimum": 64, "default": 1024 },
        "steps": { "type": "integer", "minimum": 1, "default": 20 },
        "cfg_scale": { "type": "number", "default": 6.5 },
        "seed": { "type": "integer", "default": -1 },
        "sampler": { "type": "string", "default": "auto", "description": "auto | FlowMatch Euler | Euler a | Euler | DPM++ 2M" },
        "batch_size": { "type": "integer", "minimum": 1, "default": 1 },
        "batch_count": { "type": "integer", "minimum": 1, "default": 1 },
        "vram_profile": { "type": "string", "enum": ["auto", "speed", "low_vram", "big_image"], "default": "auto" },
        "compile_unet": { "type": "boolean", "default": false },
        "tiled_vae": { "type": "boolean" },
        "tiled_diffusion": { "type": "boolean" },
        "init_image_path": { "type": "string", "description": "Path to source image inside outputs directory (preferred over init_image_b64)." },
        "mask_image_path": { "type": "string", "description": "Path to inpaint mask image inside outputs directory (preferred over mask_image_b64)." },
        "init_image_b64": { "type": "string" },
        "mask_image_b64": { "type": "string" },
        "denoising_strength": { "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.75 },
        "upscale_factor": { "type": "number", "minimum": 1.0, "default": 1.0 },
        "hires_upscaler": { "type": "string" },
        "hires_steps": { "type": "integer", "minimum": 0, "default": 0 },
        "hires_denoise": { "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.42 },
        "moss_layout": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": { "type": "string", "default": "object" },
                    "text": { "type": "string" },
                    "bbox": { "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4 }
                }
            }
        }
    })
}

fn tool_definitions() -> Vec<Value> {
    let mut sync_gen_props = generate_properties();
    if let Some(map) = sync_gen_props.as_object_mut() {
        map.insert("include_preview".to_string(), json!({ "type": "boolean", "default": true }));
        map.insert("preview_max_dim".to_string(), json!({ "type": "integer", "minimum": 64, "maximum": 1024, "default": 512 }));
    }
    let async_gen_props = generate_properties();

    vec![
        tool_def(
            "get_health",
            "Get Arc-Forge supervisor status, XPU availability, active model, architecture, and queue depth.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(true, false, true, false),
        ),
        tool_def(
            "get_memory",
            "Get detailed Intel Arc XPU and system RAM memory usage and device metadata.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(true, false, true, false),
        ),
        tool_def(
            "plan_vram",
            "Compute a VRAM execution plan (stage isolation, tiled VAE, tiled diffusion, offload budget) before loading or generating.",
            json!({
                "type": "object",
                "properties": {
                    "model": { "type": "string", "description": "Checkpoint name from list_models." },
                    "arch": { "type": "string", "description": "Model architecture override (e.g. sdxl, flux, sd35, z_image, moss_image)." },
                    "model_size_mb": { "type": "number", "description": "Estimated checkpoint size in MB when model is omitted." },
                    "width": { "type": "integer", "minimum": 64, "default": 1024 },
                    "height": { "type": "integer", "minimum": 64, "default": 1024 },
                    "profile": { "type": "string", "enum": ["auto", "speed", "low_vram", "big_image"], "default": "auto" }
                }
            }),
            ann(true, false, true, false),
        ),
        tool_def(
            "list_models",
            "List locally installed checkpoints/diffusion models and detected architectures.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(true, false, true, false),
        ),
        tool_def(
            "list_recipes",
            "List built-in Arc-Forge model recipes and downloadable dependency packs.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(true, false, true, false),
        ),
        tool_def(
            "list_loras",
            "List locally installed LoRA adapters.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(true, false, true, false),
        ),
        tool_def(
            "list_upscalers",
            "List locally installed Spandrel neural upscaler models (ESRGAN, SwinIR, etc.).",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(true, false, true, false),
        ),
        tool_def(
            "load_model",
            "Load a checkpoint onto the Intel Arc XPU worker, optionally compiling the UNet.",
            json!({
                "type": "object",
                "properties": {
                    "model": { "type": "string", "description": "Model name or path returned by list_models." },
                    "compile_unet": { "type": "boolean", "default": false }
                },
                "required": ["model"]
            }),
            ann(false, false, true, false),
        ),
        tool_def(
            "unload_model",
            "Unload the active model from the XPU worker and flush VRAM.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(false, false, true, false),
        ),
        tool_def(
            "download_dependency",
            "Start downloading a model recipe dependency (e.g. Qwen3.5-9B or Flux encoder) in the Python worker.",
            json!({
                "type": "object",
                "properties": {
                    "dependency_id": { "type": "string" },
                    "variant": { "type": "string", "enum": ["q4", "fp16"], "default": "q4" }
                },
                "required": ["dependency_id"]
            }),
            ann(false, false, false, true),
        ),
        tool_def(
            "list_dependency_downloads",
            "List active and completed recipe dependency downloads inside the Python worker.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(true, false, true, false),
        ),
        tool_def(
            "generate_image",
            "Synchronously enqueue and run image generation/editing through the shared FIFO queue, returning metadata plus compact JPEG preview(s).",
            json!({ "type": "object", "properties": sync_gen_props, "required": ["prompt"] }),
            ann(false, false, false, false),
        ),
        tool_def(
            "upscale_image",
            "Synchronously enqueue and run Spandrel neural upscaling (or Lanczos fallback). Accepts image_path inside outputs or image_b64.",
            json!({
                "type": "object",
                "properties": {
                    "image_path": { "type": "string", "description": "Path to image inside outputs directory (preferred over image_b64)." },
                    "image_b64": { "type": "string" },
                    "model": { "type": "string" },
                    "scale": { "type": "number", "default": 2.0 },
                    "tile_size": { "type": "integer", "default": 384 },
                    "overlap": { "type": "integer", "default": 32 },
                    "include_preview": { "type": "boolean", "default": true },
                    "preview_max_dim": { "type": "integer", "minimum": 64, "maximum": 1024, "default": 512 }
                }
            }),
            ann(false, false, false, false),
        ),
        tool_def(
            "start_generation",
            "Enqueue an asynchronous image generation job and return immediately with job_id (prevents MCP timeouts on Flux/MOSS/4K). Poll with wait_for_job or get_job.",
            json!({ "type": "object", "properties": async_gen_props, "required": ["prompt"] }),
            ann(false, false, false, false),
        ),
        tool_def(
            "start_upscale",
            "Enqueue an asynchronous upscale job and return immediately with job_id.",
            json!({
                "type": "object",
                "properties": {
                    "image_path": { "type": "string" },
                    "image_b64": { "type": "string" },
                    "model": { "type": "string" },
                    "scale": { "type": "number", "default": 2.0 },
                    "tile_size": { "type": "integer", "default": 384 },
                    "overlap": { "type": "integer", "default": 32 }
                }
            }),
            ann(false, false, false, false),
        ),
        tool_def(
            "list_jobs",
            "List queued, running, and recently completed generation/upscale jobs.",
            json!({
                "type": "object",
                "properties": { "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 40 } }
            }),
            ann(true, false, true, false),
        ),
        tool_def(
            "get_job",
            "Get current status and result of a queued/completed job, including compact JPEG preview when done.",
            json!({
                "type": "object",
                "properties": {
                    "job_id": { "type": "string" },
                    "include_preview": { "type": "boolean", "default": true },
                    "preview_max_dim": { "type": "integer", "minimum": 64, "maximum": 1024, "default": 512 }
                },
                "required": ["job_id"]
            }),
            ann(true, false, true, false),
        ),
        tool_def(
            "wait_for_job",
            "Wait up to timeout_secs (default 30s, max 300s) for a job to finish, returning status and compact JPEG preview if done.",
            json!({
                "type": "object",
                "properties": {
                    "job_id": { "type": "string" },
                    "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 300, "default": 30 },
                    "include_preview": { "type": "boolean", "default": true },
                    "preview_max_dim": { "type": "integer", "minimum": 64, "maximum": 1024, "default": 512 }
                },
                "required": ["job_id"]
            }),
            ann(true, false, true, false),
        ),
        tool_def(
            "cancel_job",
            "Cancel a queued job or interrupt the currently running job.",
            json!({
                "type": "object",
                "properties": { "job_id": { "type": "string" } },
                "required": ["job_id"]
            }),
            ann(false, true, true, false),
        ),
        tool_def(
            "interrupt_generation",
            "Interrupt the currently running generation step on the XPU worker.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(false, false, true, false),
        ),
        tool_def(
            "create_mask",
            "Generate a grayscale PNG inpaint mask in outputs/.masks/ from normalized [x1,y1,x2,y2] rectangles/ellipses, with optional feathering and inversion.",
            json!({
                "type": "object",
                "properties": {
                    "match_image_path": { "type": "string", "description": "Match width/height to an image inside outputs/." },
                    "width": { "type": "integer", "minimum": 64, "maximum": 8192, "default": 1024 },
                    "height": { "type": "integer", "minimum": 64, "maximum": 8192, "default": 1024 },
                    "shapes": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": { "type": "string", "enum": ["rect", "ellipse"], "default": "rect" },
                                "bbox": { "type": "array", "items": { "type": "number", "minimum": 0.0, "maximum": 1.0 }, "minItems": 4, "maxItems": 4 }
                            },
                            "required": ["bbox"]
                        }
                    },
                    "invert": { "type": "boolean", "default": false },
                    "feather_px": { "type": "integer", "minimum": 0, "maximum": 64, "default": 0 },
                    "name": { "type": "string" },
                    "include_preview": { "type": "boolean", "default": true }
                },
                "required": ["shapes"]
            }),
            ann(false, false, false, false),
        ),
        tool_def(
            "compare_images",
            "Compose 2 to 9 gallery images into a single labeled contact-sheet grid preview (optionally saved under outputs/comparisons/).",
            json!({
                "type": "object",
                "properties": {
                    "rel_paths": { "type": "array", "items": { "type": "string" }, "minItems": 2, "maxItems": 9 },
                    "cols": { "type": "integer", "minimum": 1, "maximum": 4 },
                    "tile_size": { "type": "integer", "minimum": 128, "maximum": 768, "default": 384 },
                    "save": { "type": "boolean", "default": false }
                },
                "required": ["rel_paths"]
            }),
            ann(true, false, true, false),
        ),
        tool_def(
            "save_reference_image",
            "Save a base64 reference image into outputs/.refs/ so it can be referenced via init_image_path or image_path.",
            json!({
                "type": "object",
                "properties": {
                    "image_b64": { "type": "string" },
                    "name": { "type": "string" }
                },
                "required": ["image_b64"]
            }),
            ann(false, false, false, false),
        ),
        tool_def(
            "list_gallery",
            "Search and paginate generated images in the outputs gallery, including parsed PNG prompt/LoRA metadata.",
            json!({
                "type": "object",
                "properties": {
                    "q": { "type": "string", "description": "Case-insensitive filter across filename, prompt, and parameters." },
                    "page": { "type": "integer", "minimum": 1, "default": 1 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 40 }
                }
            }),
            ann(true, false, true, false),
        ),
        tool_def(
            "read_gallery_image",
            "Read a generated gallery image and its embedded PNG metadata. Supports preview (512px JPEG), thumbnail (320px), full, or metadata_only.",
            json!({
                "type": "object",
                "properties": {
                    "rel_path": { "type": "string", "description": "Relative path inside outputs directory." },
                    "mode": { "type": "string", "enum": ["preview", "thumbnail", "full", "metadata_only"], "default": "preview" }
                },
                "required": ["rel_path"]
            }),
            ann(true, false, true, false),
        ),
        tool_def(
            "delete_gallery_image",
            "Permanently delete a generated image and its cached thumbnail from the outputs gallery.",
            json!({
                "type": "object",
                "properties": {
                    "rel_path": { "type": "string", "description": "Relative path inside outputs directory." }
                },
                "required": ["rel_path"]
            }),
            ann(false, true, true, false),
        ),
        tool_def(
            "civitai_search",
            "Search models, LoRAs, and upscalers on civitai.com or civitai.red. Returns compact metadata (including trained_words & sha256) by default.",
            json!({
                "type": "object",
                "properties": {
                    "source": { "type": "string", "enum": ["civitai.com", "civitai.red"], "default": "civitai.com" },
                    "query": { "type": "string" },
                    "types": { "type": "string", "description": "e.g. Checkpoint, LORA, Upscaler, VAE" },
                    "base_models": { "type": "string", "description": "e.g. Flux.1 D, SDXL 1.0, Pony, Illustrious, SD 1.5" },
                    "tag": { "type": "string" },
                    "sort": { "type": "string", "default": "Most Downloaded" },
                    "page": { "type": "integer", "minimum": 1, "default": 1 },
                    "cursor": { "type": "string", "description": "Cursor from previous response metadata.nextCursor / next_cursor for pagination (required when using query)." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 20 },
                    "nsfw": { "type": "string" },
                    "compact": { "type": "boolean", "default": true },
                    "api_key": { "type": "string" }
                }
            }),
            ann(true, false, true, true),
        ),
        tool_def(
            "civitai_get_model",
            "Fetch details and versions (including trigger words, files, SHA256) for a specific Civitai model ID.",
            json!({
                "type": "object",
                "properties": {
                    "model_id": { "type": "integer", "minimum": 1 },
                    "source": { "type": "string", "enum": ["civitai.com", "civitai.red"], "default": "civitai.com" },
                    "compact": { "type": "boolean", "default": true },
                    "api_key": { "type": "string" }
                },
                "required": ["model_id"]
            }),
            ann(true, false, true, true),
        ),
        tool_def(
            "civitai_download",
            "Download a Civitai model version into models/<subdir>/ in the background (supports Range resume & overwrite guard).",
            json!({
                "type": "object",
                "properties": {
                    "source": { "type": "string", "enum": ["civitai.com", "civitai.red"], "default": "civitai.com" },
                    "version_id": { "type": "integer", "minimum": 1 },
                    "filename": { "type": "string" },
                    "model_type": { "type": "string", "default": "Checkpoint", "description": "Checkpoint | LORA | LoCon | DoRA | Upscaler | VAE" },
                    "download_url": { "type": "string", "description": "Optional exact Civitai file downloadUrl (https://civitai.com|red/api/download/models/...)." },
                    "api_key": { "type": "string" },
                    "overwrite": { "type": "boolean", "default": false }
                },
                "required": ["version_id", "filename"]
            }),
            ann(false, true, false, true),
        ),
        tool_def(
            "civitai_downloads",
            "List active and completed Civitai download jobs.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(true, false, true, false),
        ),
        tool_def(
            "civitai_cancel_download",
            "Cancel an active Civitai download job and remove its partial file.",
            json!({
                "type": "object",
                "properties": { "job_id": { "type": "string" } },
                "required": ["job_id"]
            }),
            ann(false, true, true, false),
        ),
        tool_def(
            "hf_search",
            "Search models on HuggingFace Hub (FLUX, Chroma, Z-Image, MOSS-Image, GGUF, LoRAs).",
            json!({
                "type": "object",
                "properties": {
                    "search": { "type": "string" },
                    "filter": { "type": "string", "description": "Optional HF tag/pipeline filter, e.g. text-to-image, diffusions, gguf." },
                    "sort": { "type": "string", "default": "downloads" },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 20 },
                    "token": { "type": "string" }
                }
            }),
            ann(true, false, true, true),
        ),
        tool_def(
            "hf_list_files",
            "List downloadable model files (.safetensors, .gguf, .ckpt, .pt, .pth, .bin) inside a HuggingFace repo.",
            json!({
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string", "description": "e.g. black-forest-labs/FLUX.1-dev" },
                    "revision": { "type": "string", "default": "main" },
                    "token": { "type": "string" }
                },
                "required": ["repo_id"]
            }),
            ann(true, false, true, true),
        ),
        tool_def(
            "hf_download",
            "Download a model file from HuggingFace Hub into models/<subdir>/ (supports HF_TOKEN env, Range resume & overwrite guard).",
            json!({
                "type": "object",
                "properties": {
                    "repo_id": { "type": "string" },
                    "file_path": { "type": "string" },
                    "revision": { "type": "string", "default": "main" },
                    "model_type": { "type": "string", "default": "Checkpoint", "description": "Checkpoint | LORA | unet | clip | VAE | Upscaler | shared" },
                    "token": { "type": "string" },
                    "overwrite": { "type": "boolean", "default": false }
                },
                "required": ["repo_id", "file_path"]
            }),
            ann(false, true, false, true),
        ),
        tool_def(
            "hf_downloads",
            "List active and completed HuggingFace Hub download jobs.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(true, false, true, false),
        ),
        tool_def(
            "hf_cancel_download",
            "Cancel an active HuggingFace Hub download job and remove its partial file.",
            json!({
                "type": "object",
                "properties": { "job_id": { "type": "string" } },
                "required": ["job_id"]
            }),
            ann(false, true, true, false),
        ),
        tool_def(
            "list_presets",
            "List built-in and saved user generation presets.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(true, false, true, false),
        ),
        tool_def(
            "save_preset",
            "Create or update a named generation preset persisted in outputs/.presets.json.",
            json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "description": { "type": "string" },
                    "model": { "type": "string" },
                    "loras": { "type": "array" },
                    "width": { "type": "integer", "default": 1024 },
                    "height": { "type": "integer", "default": 1024 },
                    "steps": { "type": "integer", "default": 20 },
                    "cfg_scale": { "type": "number", "default": 6.5 },
                    "sampler": { "type": "string", "default": "auto" },
                    "vram_profile": { "type": "string", "default": "auto" },
                    "negative_prompt": { "type": "string", "default": "" },
                    "prompt_prefix": { "type": "string", "default": "" },
                    "prompt_suffix": { "type": "string", "default": "" },
                    "upscale_factor": { "type": "number", "default": 1.0 },
                    "hires_upscaler": { "type": "string" },
                    "hires_steps": { "type": "integer", "default": 0 },
                    "hires_denoise": { "type": "number", "default": 0.42 }
                },
                "required": ["name"]
            }),
            ann(false, false, true, false),
        ),
        tool_def(
            "delete_preset",
            "Delete a saved user preset.",
            json!({
                "type": "object",
                "properties": { "name": { "type": "string" } },
                "required": ["name"]
            }),
            ann(false, true, true, false),
        ),
        tool_def(
            "run_preset",
            "Run a named preset with a prompt and optional parameter overrides (synchronously or via async_mode=true).",
            json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "prompt": { "type": "string" },
                    "async_mode": { "type": "boolean", "default": false },
                    "seed": { "type": "integer" },
                    "steps": { "type": "integer" },
                    "cfg_scale": { "type": "number" },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "model": { "type": "string" },
                    "negative_prompt": { "type": "string" },
                    "replace_negative": { "type": "boolean", "default": false },
                    "init_image_path": { "type": "string" },
                    "mask_image_path": { "type": "string" },
                    "denoising_strength": { "type": "number" },
                    "vram_profile": { "type": "string" },
                    "upscale_factor": { "type": "number" },
                    "include_preview": { "type": "boolean", "default": true },
                    "preview_max_dim": { "type": "integer", "minimum": 64, "maximum": 1024, "default": 512 }
                },
                "required": ["name", "prompt"]
            }),
            ann(false, false, false, false),
        ),
        tool_def(
            "worker_status",
            "Get Rust WorkerSupervisor process status, health, and restart count.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(true, false, true, false),
        ),
        tool_def(
            "worker_restart",
            "Terminate and restart the supervised Python XPU worker process.",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            ann(false, true, false, false),
        ),
    ]
}

fn static_resources() -> Vec<Value> {
    vec![
        json!({
            "uri": "arcforge://status",
            "name": "Arc-Forge Status",
            "description": "Combined supervisor status, Python XPU health, and VRAM memory snapshot.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "arcforge://models",
            "name": "Installed Models",
            "description": "List of locally installed checkpoints and diffusion models.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "arcforge://loras",
            "name": "Installed LoRAs",
            "description": "List of locally installed LoRA adapters.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "arcforge://upscalers",
            "name": "Installed Upscalers",
            "description": "List of locally installed Spandrel neural upscalers.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "arcforge://recipes",
            "name": "Model Recipes",
            "description": "Built-in model recipes and dependency packs.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "arcforge://jobs",
            "name": "Generation Job Queue",
            "description": "Queued, running, and recently completed generation/upscale jobs.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "arcforge://presets",
            "name": "Generation Presets",
            "description": "Built-in and user-saved generation presets.",
            "mimeType": "application/json"
        }),
        json!({
            "uri": "arcforge://gallery",
            "name": "Outputs Gallery",
            "description": "Latest 60 generated images with embedded prompt/LoRA metadata.",
            "mimeType": "application/json"
        }),
    ]
}

fn resource_templates() -> Vec<Value> {
    vec![
        json!({
            "uriTemplate": "arcforge://gallery/{rel_path}",
            "name": "Gallery Image",
            "description": "Original generated image file from outputs/.",
            "mimeType": "image/png"
        }),
        json!({
            "uriTemplate": "arcforge://gallery/thumb/{rel_path}",
            "name": "Gallery Thumbnail",
            "description": "Cached 320px JPEG thumbnail of a gallery image.",
            "mimeType": "image/jpeg"
        }),
        json!({
            "uriTemplate": "arcforge://gallery/meta/{rel_path}",
            "name": "Gallery Metadata",
            "description": "Extracted PNG generation parameters and JSON metadata for a gallery image.",
            "mimeType": "application/json"
        }),
    ]
}

fn prompt_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "generate_and_refine",
            "description": "Workflow to check XPU health, plan VRAM, generate an image, inspect its preview, and iterate.",
            "arguments": [
                { "name": "goal", "description": "Visual goal / prompt direction.", "required": true },
                { "name": "model", "description": "Optional preferred model name.", "required": false }
            ]
        }),
        json!({
            "name": "inpaint_region",
            "description": "Workflow to inspect an existing gallery image, create a mask, and inpaint a region.",
            "arguments": [
                { "name": "rel_path", "description": "Relative path of target image inside outputs/.", "required": true },
                { "name": "edit_prompt", "description": "Prompt describing the replacement inside the mask.", "required": true }
            ]
        }),
        json!({
            "name": "vram_safe_4k",
            "description": "Workflow to generate 2K/4K images safely inside Intel Arc 8GB-12GB VRAM using presets and tiled upscaling.",
            "arguments": [
                { "name": "prompt", "description": "Scene prompt to render at high resolution.", "required": true }
            ]
        }),
    ]
}

pub async fn mcp_post_handler(
    State(state): State<McpState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let text = match std::str::from_utf8(&body) {
        Ok(t) => t,
        Err(e) => {
            return (
                StatusCode::OK,
                Json(jsonrpc_error(Value::Null, -32700, format!("Parse error: {e}"), None)),
            )
                .into_response();
        }
    };

    let msg: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::OK,
                Json(jsonrpc_error(Value::Null, -32700, format!("Parse error: {e}"), None)),
            )
                .into_response();
        }
    };

    let is_init = msg.get("method").and_then(|v| v.as_str()) == Some("initialize");

    let session_id = headers
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .or_else(|| if is_init { Some(next_session_id()) } else { None });

    match state.handle_message(msg).await {
        Some(resp) => {
            let mut http_resp = (StatusCode::OK, Json(resp)).into_response();
            if let Some(sid) = session_id {
                if let Ok(hv) = HeaderValue::from_str(&sid) {
                    http_resp
                        .headers_mut()
                        .insert(header::HeaderName::from_static("mcp-session-id"), hv);
                }
            }
            http_resp
        }
        None => StatusCode::ACCEPTED.into_response(),
    }
}

pub async fn mcp_get_handler() -> StatusCode {
    StatusCode::METHOD_NOT_ALLOWED
}

pub async fn mcp_delete_handler() -> StatusCode {
    StatusCode::NO_CONTENT
}

pub async fn run_stdio(state: McpState) -> anyhow::Result<()> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response_opt = match serde_json::from_str::<Value>(trimmed) {
            Ok(msg) => state.handle_message(msg).await,
            Err(e) => Some(jsonrpc_error(
                Value::Null,
                -32700,
                format!("Parse error: {e}"),
                None,
            )),
        };
        if let Some(resp) = response_opt {
            let serialized = serde_json::to_string(&resp)?;
            stdout.write_all(serialized.as_bytes()).await?;
            stdout.write_all(b"\n").await?;
            stdout.flush().await?;
        }
    }

    Ok(())
}

pub async fn run_stdio_bridge(gateway_url: &str, api_token: Option<&str>) -> anyhow::Result<()> {
    let endpoint = format!("{}/mcp", gateway_url.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3600))
        .build()?;
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();
    let mut session_id: Option<String> = None;

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = jsonrpc_error(Value::Null, -32700, format!("Parse error: {e}"), None);
                stdout.write_all(serde_json::to_string(&err)?.as_bytes()).await?;
                stdout.write_all(b"\n").await?;
                stdout.flush().await?;
                continue;
            }
        };

        let mut req = client
            .post(&endpoint)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::ACCEPT, "application/json, text/event-stream")
            .json(&msg);
        if let Some(ref sid) = session_id {
            req = req.header("mcp-session-id", sid);
        }
        if let Some(tok) = api_token.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.bearer_auth(tok);
        }

        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                if let Some(id) = msg.get("id").cloned() {
                    let err = jsonrpc_error(id, -32603, format!("Gateway unreachable: {e}"), None);
                    stdout.write_all(serde_json::to_string(&err)?.as_bytes()).await?;
                    stdout.write_all(b"\n").await?;
                    stdout.flush().await?;
                }
                continue;
            }
        };

        if let Some(sid) = resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
            .filter(|s| !s.is_empty())
        {
            session_id = Some(sid.to_string());
        }

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if status == reqwest::StatusCode::ACCEPTED || body.trim().is_empty() {
            continue;
        }
        stdout.write_all(body.trim().as_bytes()).await?;
        stdout.write_all(b"\n").await?;
        stdout.flush().await?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        routing::{get, post},
        Router,
    };
    use std::io::BufWriter;
    use tokio::sync::Mutex as TokioMutex;

    fn write_solid_png(path: &Path, w_px: u32, h_px: u32, prompt: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let file = std::fs::File::create(path).unwrap();
        let mut encoder = png::Encoder::new(BufWriter::new(file), w_px, h_px);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .add_text_chunk("parameters".to_string(), format!("{prompt}\nSteps: 10"))
            .unwrap();
        encoder
            .add_text_chunk(
                "arc_forge_meta".to_string(),
                json!({ "prompt": prompt, "steps": 10, "seed": 42 }).to_string(),
            )
            .unwrap();
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(&vec![120u8; (w_px * h_px * 3) as usize])
            .unwrap();
    }

    fn encode_solid_png_b64(w_px: u32, h_px: u32) -> String {
        let mut buf = Vec::new();
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(w_px, h_px, Rgb([40, 120, 220])));
        img.write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        B64.encode(buf)
    }

    fn make_test_state(tmp: &Path, python_url: String) -> McpState {
        let sup = WorkerSupervisor::new(
            "python3".into(),
            PathBuf::from("server.py"),
            "127.0.0.1".into(),
            7861,
            tmp.to_path_buf(),
            tmp.to_path_buf(),
            false,
        );
        let proxy = ProxyState {
            client: reqwest::Client::new(),
            python_base_url: python_url,
        };
        let jobs = JobManager::new(proxy.clone(), tmp.to_path_buf());
        jobs.start_worker();
        McpState {
            proxy,
            gallery: GalleryState::new(tmp.to_path_buf()),
            civitai: CivitaiState::new(tmp.to_path_buf()).unwrap(),
            hf: HfState::new(tmp.to_path_buf()).unwrap(),
            jobs,
            presets: PresetState::new(tmp.to_path_buf()),
            supervisor: sup,
        }
    }

    #[tokio::test]
    async fn mcp_protocol_lifecycle_tools_and_prompts() {
        let tmp = std::env::temp_dir().join(format!("arc_forge_mcp_proto_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let state = make_test_state(&tmp, "http://127.0.0.1:1".into());

        let init = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2024-11-05" }
            }))
            .await
            .unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
        assert_eq!(init["result"]["serverInfo"]["name"], "arc-forge");

        let notif = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }))
            .await;
        assert!(notif.is_none());

        let ping = state
            .handle_message(json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }))
            .await
            .unwrap();
        assert_eq!(ping["result"], json!({}));

        let bad = state
            .handle_message(json!({ "jsonrpc": "1.0", "id": 3, "method": "ping" }))
            .await
            .unwrap();
        assert_eq!(bad["error"]["code"], -32600);

        let unk = state
            .handle_message(json!({ "jsonrpc": "2.0", "id": 4, "method": "nope/foo" }))
            .await
            .unwrap();
        assert_eq!(unk["error"]["code"], -32601);

        let tools_resp = state
            .handle_message(json!({ "jsonrpc": "2.0", "id": 5, "method": "tools/list" }))
            .await
            .unwrap();
        let tools = tools_resp["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 42);
        for t in tools {
            assert_eq!(t["inputSchema"]["type"], "object");
            assert!(t["annotations"].is_object());
        }

        let unk_tool = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": { "name": "nonexistent_tool", "arguments": {} }
            }))
            .await
            .unwrap();
        assert_eq!(unk_tool["error"]["code"], -32602);

        let prompts_list = state
            .handle_message(json!({ "jsonrpc": "2.0", "id": 7, "method": "prompts/list" }))
            .await
            .unwrap();
        assert_eq!(prompts_list["result"]["prompts"].as_array().unwrap().len(), 3);

        let prompt_ok = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "prompts/get",
                "params": { "name": "vram_safe_4k", "arguments": { "prompt": "forest temple" } }
            }))
            .await
            .unwrap();
        assert!(prompt_ok["result"]["messages"][0]["content"]["text"]
            .as_str()
            .unwrap()
            .contains("forest temple"));

        let prompt_bad = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "prompts/get",
                "params": { "name": "unknown_prompt" }
            }))
            .await
            .unwrap();
        assert_eq!(prompt_bad["error"]["code"], -32602);

        let batch = state
            .handle_message(json!([
                { "jsonrpc": "2.0", "method": "notifications/initialized" },
                { "jsonrpc": "2.0", "id": 10, "method": "ping" }
            ]))
            .await
            .unwrap();
        let batch_arr = batch.as_array().unwrap();
        assert_eq!(batch_arr.len(), 1);
        assert_eq!(batch_arr[0]["id"], 10);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn mcp_vision_mask_compare_reference_presets_and_gallery() {
        let tmp = std::env::temp_dir().join(format!("arc_forge_mcp_gal_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let sub = tmp.join("2026-12-13");
        std::fs::create_dir_all(&sub).unwrap();
        let img1 = sub.join("sample1.png");
        let img2 = sub.join("sample2.png");
        write_solid_png(&img1, 768, 512, "golden mecha");
        write_solid_png(&img2, 768, 512, "silver mecha");

        let state = make_test_state(&tmp, "http://127.0.0.1:1".into());

        // create_mask matching sample1.png dimensions with feather & invert
        let mask_res = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "create_mask",
                    "arguments": {
                        "match_image_path": "2026-12-13/sample1.png",
                        "shapes": [
                            { "kind": "rect", "bbox": [0.1, 0.1, 0.5, 0.5] },
                            { "kind": "ellipse", "bbox": [0.5, 0.5, 0.9, 0.9] }
                        ],
                        "invert": true,
                        "feather_px": 4,
                        "name": "unit_mask"
                    }
                }
            }))
            .await
            .unwrap();
        assert_eq!(mask_res["result"]["isError"], false);
        let mask_info: Value =
            serde_json::from_str(mask_res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(mask_info["rel_path"], ".masks/unit_mask.png");
        assert_eq!(mask_info["width"], 768);
        assert_eq!(mask_info["height"], 512);
        assert_eq!(mask_res["result"]["content"][1]["mimeType"], "image/jpeg");

        // compare_images 2x1 saved grid
        let cmp_res = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "compare_images",
                    "arguments": {
                        "rel_paths": ["2026-12-13/sample1.png", "2026-12-13/sample2.png"],
                        "tile_size": 192,
                        "save": true
                    }
                }
            }))
            .await
            .unwrap();
        assert_eq!(cmp_res["result"]["isError"], false);
        let cmp_info: Value =
            serde_json::from_str(cmp_res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert!(cmp_info["saved_rel_path"].as_str().unwrap().starts_with("comparisons/compare_"));
        assert_eq!(cmp_res["result"]["content"][1]["mimeType"], "image/jpeg");

        // save_reference_image
        let ref_b64 = encode_solid_png_b64(128, 128);
        let ref_res = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "save_reference_image",
                    "arguments": { "image_b64": ref_b64, "name": "pose_ref" }
                }
            }))
            .await
            .unwrap();
        assert_eq!(ref_res["result"]["isError"], false);
        assert!(tmp.join(".refs").join("pose_ref.png").is_file());

        // presets tools & resource
        let lp = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": { "name": "list_presets", "arguments": {} }
            }))
            .await
            .unwrap();
        assert_eq!(lp["result"]["isError"], false);

        let sp = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "save_preset",
                    "arguments": { "name": "my_custom", "width": 896, "height": 1152, "steps": 16 }
                }
            }))
            .await
            .unwrap();
        assert_eq!(sp["result"]["isError"], false);

        let rp = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "resources/read",
                "params": { "uri": "arcforge://presets" }
            }))
            .await
            .unwrap();
        assert!(rp["result"]["contents"][0]["text"]
            .as_str()
            .unwrap()
            .contains("my_custom"));

        let dp = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": { "name": "delete_preset", "arguments": { "name": "my_custom" } }
            }))
            .await
            .unwrap();
        assert_eq!(dp["result"]["isError"], false);

        // gallery tools + path traversal rejection
        let list_res = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": { "name": "list_gallery", "arguments": { "q": "golden mecha" } }
            }))
            .await
            .unwrap();
        let list_json: Value =
            serde_json::from_str(list_res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(list_json["total"], 1);

        let bad = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "read_gallery_image",
                    "arguments": { "rel_path": "../Cargo.toml" }
                }
            }))
            .await
            .unwrap();
        assert_eq!(bad["result"]["isError"], true);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn mcp_python_async_jobs_presets_and_downloads() {
        let tmp = std::env::temp_dir().join(format!("arc_forge_mcp_py_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let init_path = tmp.join("seed_init.png");
        write_solid_png(&init_path, 640, 640, "init");

        let out_gen_path = tmp.join("gen_out.png");
        write_solid_png(&out_gen_path, 768, 768, "generated");
        let out_up_path = tmp.join("up_out.png");
        write_solid_png(&out_up_path, 1024, 1024, "upscaled");

        let png_b64 = encode_solid_png_b64(768, 768);
        let captured_gen = Arc::new(TokioMutex::new(None::<Value>));
        let captured_up = Arc::new(TokioMutex::new(None::<Value>));

        let cap_gen_clone = captured_gen.clone();
        let cap_up_clone = captured_up.clone();
        let out_gen_str = out_gen_path.to_string_lossy().to_string();
        let out_up_str = out_up_path.to_string_lossy().to_string();
        let png_b64_gen = png_b64.clone();
        let png_b64_up = png_b64.clone();

        let mock_app = Router::new()
            .route("/api/v1/health", get(|| async { Json(json!({"status": "ok", "xpu_available": true})) }))
            .route("/api/v1/memory", get(|| async { Json(json!({"free_mb": 9000})) }))
            .route("/api/v1/models", get(|| async { Json(json!({"models": [{"name": "flux.safetensors", "arch": "flux"}]})) }))
            .route("/api/v1/models/downloads", get(|| async { Json(json!({"downloads": []})) }))
            .route("/api/v1/plan", post(|Json(body): Json<Value>| async move { Json(json!({"profile": body["profile"], "tiled_vae": false})) }))
            .route("/api/v1/models/load", post(|Json(body): Json<Value>| async move { Json(json!({"status": "loaded", "model": body["model"]})) }))
            .route("/api/v1/models/unload", post(|| async { Json(json!({"status": "unloaded", "previous_model": "flux.safetensors"})) }))
            .route("/api/v1/interrupt", post(|| async { Json(json!({"interrupted": true})) }))
            .route(
                "/api/v1/generate",
                post(move |Json(body): Json<Value>| {
                    let cap = cap_gen_clone.clone();
                    let p = out_gen_str.clone();
                    let b = png_b64_gen.clone();
                    async move {
                        *cap.lock().await = Some(body);
                        Json(json!({
                            "images": [b],
                            "paths": [p],
                            "seed": 42,
                            "seeds": [42],
                            "batch_size": 1,
                            "batch_count": 1,
                            "elapsed_s": 0.5,
                            "plan": { "tiled_vae": false },
                            "metadata": { "prompt": "astronaut" }
                        }))
                    }
                }),
            )
            .route(
                "/api/v1/upscale",
                post(move |Json(body): Json<Value>| {
                    let cap = cap_up_clone.clone();
                    let p = out_up_str.clone();
                    let b = png_b64_up.clone();
                    async move {
                        *cap.lock().await = Some(body);
                        Json(json!({
                            "image": b,
                            "path": p,
                            "width": 1024,
                            "height": 1024
                        }))
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let state = make_test_state(&tmp, format!("http://{addr}"));

        for (tool, args) in [
            ("get_health", json!({})),
            ("get_memory", json!({})),
            ("list_models", json!({})),
            ("list_dependency_downloads", json!({})),
            ("plan_vram", json!({"width": 1024, "height": 1024, "profile": "auto"})),
            ("load_model", json!({"model": "flux.safetensors"})),
            ("unload_model", json!({})),
            ("interrupt_generation", json!({})),
        ] {
            let res = state
                .handle_message(json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": { "name": tool, "arguments": args }
                }))
                .await
                .unwrap();
            assert_eq!(res["result"]["isError"], false, "tool {tool} failed: {res}");
        }

        // Synchronous generate_image runs through JobManager FIFO queue & returns preview
        let gen_res = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "generate_image",
                    "arguments": {
                        "prompt": "astronaut",
                        "init_image_path": "seed_init.png",
                        "preview_max_dim": 256
                    }
                }
            }))
            .await
            .unwrap();
        assert_eq!(gen_res["result"]["isError"], false);
        let gen_content = gen_res["result"]["content"].as_array().unwrap();
        assert_eq!(gen_content.len(), 2);
        assert_eq!(gen_content[1]["mimeType"], "image/jpeg");
        let gen_summary: Value =
            serde_json::from_str(gen_content[0]["text"].as_str().unwrap()).unwrap();
        assert!(gen_summary.get("images").is_none());
        assert_eq!(gen_summary["rel_paths"][0], "gen_out.png");
        assert!(gen_summary["job_id"].as_str().unwrap().starts_with("job-"));
        assert!(!captured_gen.lock().await.clone().unwrap()["init_image_b64"].as_str().unwrap().is_empty());

        // Async start_generation + wait_for_job + list_jobs + arcforge://jobs resource
        let start_res = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": { "name": "start_generation", "arguments": { "prompt": "async mountain" } }
            }))
            .await
            .unwrap();
        let job_json: Value =
            serde_json::from_str(start_res["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let jid = job_json["id"].as_str().unwrap();

        let wait_res = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": { "name": "wait_for_job", "arguments": { "job_id": jid, "timeout_secs": 10 } }
            }))
            .await
            .unwrap();
        assert_eq!(wait_res["result"]["isError"], false);
        assert_eq!(wait_res["result"]["content"].as_array().unwrap().len(), 2);

        let jobs_res = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 23,
                "method": "resources/read",
                "params": { "uri": "arcforge://jobs" }
            }))
            .await
            .unwrap();
        assert!(jobs_res["result"]["contents"][0]["text"].as_str().unwrap().contains(jid));

        // run_preset
        let preset_run = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 24,
                "method": "tools/call",
                "params": { "name": "run_preset", "arguments": { "name": "fast_draft", "prompt": "sunset fox" } }
            }))
            .await
            .unwrap();
        assert_eq!(preset_run["result"]["isError"], false);

        // upscale_image
        let up_res = state
            .handle_message(json!({
                "jsonrpc": "2.0",
                "id": 25,
                "method": "tools/call",
                "params": {
                    "name": "upscale_image",
                    "arguments": { "image_path": "gen_out.png", "scale": 2.0, "preview_max_dim": 256 }
                }
            }))
            .await
            .unwrap();
        assert_eq!(up_res["result"]["isError"], false);
        assert_eq!(up_res["result"]["content"].as_array().unwrap().len(), 2);
        assert!(!captured_up.lock().await.clone().unwrap()["image_b64"].as_str().unwrap().is_empty());

        server_task.abort();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
