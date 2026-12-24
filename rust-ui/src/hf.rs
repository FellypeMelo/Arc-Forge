use axum::{
    extract::{Path as AxumPath, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};
use crate::secrets::SecretStore;
use tokio::{io::AsyncWriteExt, sync::RwLock};

static NEXT_HF_JOB_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct HfState {
    pub client: Client,
    pub models_dir: PathBuf,
    pub secrets: SecretStore,
    pub downloads: Arc<RwLock<HashMap<String, HfDownloadJob>>>,
    pub cancel_flags: Arc<RwLock<HashMap<String, Arc<AtomicBool>>>>,
}

impl HfState {
    #[cfg(test)]
    pub fn new(models_dir: PathBuf) -> anyhow::Result<Self> {
        let env_path = crate::secrets::default_env_path(&models_dir);
        Self::with_secrets(models_dir, SecretStore::load(env_path))
    }

    pub fn with_secrets(models_dir: PathBuf, secrets: SecretStore) -> anyhow::Result<Self> {
        let client = Client::builder()
            .timeout(Duration::from_secs(3600))
            .user_agent("Arc-Forge/2.2 (XPU Studio)")
            .build()?;
        Ok(Self {
            client,
            models_dir,
            secrets,
            downloads: Arc::new(RwLock::new(HashMap::new())),
            cancel_flags: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    pub fn resolve_token(&self, explicit: Option<&str>) -> Option<String> {
        if let Some(t) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            return Some(t.to_string());
        }
        self.secrets
            .hf_token()
            .or_else(|| resolve_hf_token(None))
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct HfDownloadJob {
    pub id: String,
    pub repo_id: String,
    pub revision: String,
    pub file_path: String,
    pub filename: String,
    pub target_path: String,
    pub subdir: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub progress: f32,
    pub status: String, // "downloading" | "done" | "error" | "cancelled"
    pub error: Option<String>,
    pub created_at: i64,
}

#[derive(Deserialize, Default)]
pub struct HfSearchQuery {
    pub search: Option<String>,
    pub filter: Option<String>,
    pub sort: Option<String>,
    pub limit: Option<u32>,
}

#[derive(Deserialize)]
pub struct HfFilesQuery {
    pub repo_id: String,
    pub revision: Option<String>,
}

#[derive(Deserialize)]
pub struct HfDownloadReq {
    pub repo_id: String,
    pub file_path: String,
    pub revision: Option<String>,
    pub model_type: Option<String>,
    pub token: Option<String>,
    pub overwrite: Option<bool>,
}

pub fn resolve_hf_token(explicit: Option<&str>) -> Option<String> {
    if let Some(t) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(t.to_string());
    }
    std::env::var("HF_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn validate_repo_id(raw: &str) -> Result<String, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains("..") {
        return Err("Invalid repo_id (expected 'owner/repo')");
    }
    let mut parts = trimmed.split('/');
    let Some(owner) = parts.next() else {
        return Err("Invalid repo_id (expected 'owner/repo')");
    };
    let Some(repo) = parts.next() else {
        return Err("Invalid repo_id (expected 'owner/repo')");
    };
    if parts.next().is_some() || owner.is_empty() || repo.is_empty() {
        return Err("Invalid repo_id (expected 'owner/repo')");
    }
    let valid_seg = |s: &str| {
        s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    };
    if !valid_seg(owner) || !valid_seg(repo) {
        return Err("Invalid characters in repo_id");
    }
    Ok(format!("{owner}/{repo}"))
}

pub fn validate_revision(raw: Option<&str>) -> Result<String, &'static str> {
    let rev = raw.unwrap_or("main").trim();
    if rev.is_empty()
        || rev.contains("..")
        || rev.contains('/')
        || rev.contains('\\')
        || rev.contains('\0')
        || !rev
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err("Invalid revision");
    }
    Ok(rev.to_string())
}

pub fn validate_hf_file_path(raw: &str) -> Result<(String, String), &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.contains('\0')
    {
        return Err("Invalid file_path");
    }
    let clean_segments: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if clean_segments.is_empty() {
        return Err("Invalid file_path");
    }
    let filename = (*clean_segments.last().unwrap()).to_string();
    let lower = filename.to_ascii_lowercase();
    let allowed = [".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".bin"];
    if !allowed.iter().any(|ext| lower.ends_with(ext)) {
        return Err("Unsupported model file extension");
    }
    Ok((clean_segments.join("/"), filename))
}

pub fn target_subdir(model_type: &str) -> &'static str {
    match model_type.trim().to_ascii_lowercase().as_str() {
        "lora" | "locon" | "dora" => "Lora",
        "upscaler" => "ESRGAN",
        "vae" => "VAE",
        "unet" | "diffusion" => "unet",
        "clip" | "text_encoder" => "clip",
        "shared" => "shared",
        _ => "Stable-diffusion",
    }
}

fn is_downloadable_model_file(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    [".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

fn err_json(status: StatusCode, msg: &str) -> (StatusCode, Value) {
    (status, json!({ "error": msg }))
}

impl HfState {
    pub async fn search_models(
        &self,
        q: &HfSearchQuery,
        token: Option<&str>,
    ) -> Result<Value, (StatusCode, Value)> {
        let limit = q.limit.unwrap_or(20).clamp(1, 50);
        let sort = q.sort.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or("downloads");

        let mut params: Vec<(&str, String)> = vec![
            ("limit", limit.to_string()),
            ("sort", sort.to_string()),
            ("direction", "-1".to_string()),
        ];
        if let Some(s) = q.search.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            params.push(("search", s.to_string()));
        }
        if let Some(f) = q.filter.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            params.push(("filter", f.to_string()));
        }

        let mut req = self.client.get("https://huggingface.co/api/models").query(&params);
        if let Some(tok) = self.resolve_token(token) {
            req = req.bearer_auth(tok);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| err_json(StatusCode::BAD_GATEWAY, &format!("Could not reach huggingface.co: {e}")))?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .map_err(|e| err_json(StatusCode::BAD_GATEWAY, &format!("Failed reading huggingface.co response: {e}")))?;
        if !status.is_success() {
            return Err(err_json(StatusCode::BAD_GATEWAY, &format!("huggingface.co returned HTTP {status}")));
        }

        let parsed: Vec<Value> = serde_json::from_str(&body)
            .map_err(|e| err_json(StatusCode::BAD_GATEWAY, &format!("Invalid JSON from huggingface.co: {e}")))?;

        let items: Vec<Value> = parsed
            .into_iter()
            .map(|m| {
                let id = m.get("id").and_then(|v| v.as_str()).unwrap_or_default().to_string();
                let tags: Vec<Value> = m
                    .get("tags")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().take(10).cloned().collect())
                    .unwrap_or_default();
                json!({
                    "id": id,
                    "downloads": m.get("downloads").cloned().unwrap_or(Value::Null),
                    "likes": m.get("likes").cloned().unwrap_or(Value::Null),
                    "pipeline_tag": m.get("pipeline_tag").cloned().unwrap_or(Value::Null),
                    "gated": m.get("gated").cloned().unwrap_or(Value::Bool(false)),
                    "last_modified": m.get("lastModified").cloned().unwrap_or(Value::Null),
                    "tags": tags,
                    "url": format!("https://huggingface.co/{id}"),
                })
            })
            .collect();

        Ok(json!({ "items": items }))
    }

    pub async fn list_files(
        &self,
        repo_id: &str,
        revision: Option<&str>,
        token: Option<&str>,
    ) -> Result<Value, (StatusCode, Value)> {
        let repo = validate_repo_id(repo_id).map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;
        let rev = validate_revision(revision).map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;

        let url = format!("https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true");
        let mut req = self.client.get(&url);
        if let Some(tok) = self.resolve_token(token) {
            req = req.bearer_auth(tok);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| err_json(StatusCode::BAD_GATEWAY, &format!("Could not reach huggingface.co: {e}")))?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .map_err(|e| err_json(StatusCode::BAD_GATEWAY, &format!("Failed reading huggingface.co tree: {e}")))?;
        if !status.is_success() {
            return Err(err_json(StatusCode::BAD_GATEWAY, &format!("huggingface.co returned HTTP {status} for {repo}")));
        }

        let entries: Vec<Value> = serde_json::from_str(&body)
            .map_err(|e| err_json(StatusCode::BAD_GATEWAY, &format!("Invalid JSON from huggingface.co: {e}")))?;

        let files: Vec<Value> = entries
            .into_iter()
            .filter(|e| e.get("type").and_then(|t| t.as_str()) == Some("file"))
            .filter_map(|e| {
                let path = e.get("path").and_then(|v| v.as_str())?;
                if !is_downloadable_model_file(path) {
                    return None;
                }
                let filename = Path::new(path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(path)
                    .to_string();
                let size_bytes = e.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
                let size_mb = ((size_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0;
                Some(json!({
                    "path": path,
                    "filename": filename,
                    "size_bytes": size_bytes,
                    "size_mb": size_mb,
                }))
            })
            .collect();

        Ok(json!({
            "repo_id": repo,
            "revision": rev,
            "files": files,
        }))
    }

    pub async fn start_download(
        &self,
        req: HfDownloadReq,
    ) -> Result<HfDownloadJob, (StatusCode, Value)> {
        let repo = validate_repo_id(&req.repo_id).map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;
        let rev = validate_revision(req.revision.as_deref()).map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;
        let (clean_path, filename) =
            validate_hf_file_path(&req.file_path).map_err(|e| err_json(StatusCode::BAD_REQUEST, e))?;

        let subdir = target_subdir(req.model_type.as_deref().unwrap_or("Checkpoint")).to_string();
        let dest_dir = self.models_dir.join(&subdir);
        tokio::fs::create_dir_all(&dest_dir)
            .await
            .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("Failed creating model dir: {e}")))?;

        let dest_path = dest_dir.join(&filename);
        if dest_path.exists() && !req.overwrite.unwrap_or(false) {
            return Err((
                StatusCode::CONFLICT,
                json!({
                    "error": format!("File already exists: {filename}. Pass overwrite=true to replace."),
                    "existing_path": dest_path.to_string_lossy(),
                }),
            ));
        }

        let job_id = format!("hf-{}", NEXT_HF_JOB_ID.fetch_add(1, Ordering::Relaxed));
        let job = HfDownloadJob {
            id: job_id.clone(),
            repo_id: repo.clone(),
            revision: rev.clone(),
            file_path: clean_path.clone(),
            filename: filename.clone(),
            target_path: dest_path.to_string_lossy().to_string(),
            subdir,
            downloaded_bytes: 0,
            total_bytes: None,
            progress: 0.0,
            status: "downloading".to_string(),
            error: None,
            created_at: chrono::Utc::now().timestamp_millis(),
        };

        let cancel_flag = Arc::new(AtomicBool::new(false));
        self.cancel_flags
            .write()
            .await
            .insert(job_id.clone(), cancel_flag.clone());
        self.downloads.write().await.insert(job_id.clone(), job.clone());

        let downloads = self.downloads.clone();
        let cancel_flags = self.cancel_flags.clone();
        let client = self.client.clone();
        let token = self.resolve_token(req.token.as_deref());

        tokio::spawn(async move {
            let part_path = dest_path.with_extension(format!("{}.part", filename));
            let existing_len = tokio::fs::metadata(&part_path)
                .await
                .map(|m| m.len())
                .unwrap_or(0);

            let url = format!("https://huggingface.co/{repo}/resolve/{rev}/{clean_path}");
            let mut http_req = client.get(&url);
            if let Some(ref tok) = token {
                http_req = http_req.bearer_auth(tok);
            }
            if existing_len > 0 {
                http_req = http_req.header(reqwest::header::RANGE, format!("bytes={existing_len}-"));
            }

            let result: Result<(), (bool, String)> = async {
                let resp = http_req
                    .send()
                    .await
                    .map_err(|e| (false, format!("Network error: {e}")))?;
                let status = resp.status();
                let ct = resp
                    .headers()
                    .get(reqwest::header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if !status.is_success() || ct.contains("text/html") {
                    return Err((
                        false,
                        format!("HuggingFace download rejected (HTTP {status}). Check repo access / HF_TOKEN."),
                    ));
                }

                let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT && existing_len > 0;
                let mut written: u64 = if resumed { existing_len } else { 0 };
                let total = if resumed {
                    resp.content_length().map(|c| c + existing_len)
                } else {
                    resp.content_length()
                };

                if let Some(j) = downloads.write().await.get_mut(&job_id) {
                    j.downloaded_bytes = written;
                    j.total_bytes = total;
                    j.progress = total.map(|t| (written as f32 / t.max(1) as f32).min(1.0)).unwrap_or(0.0);
                }

                let mut file = if resumed {
                    tokio::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&part_path)
                        .await
                        .map_err(|e| (false, format!("File open failed: {e}")))?
                } else {
                    tokio::fs::File::create(&part_path)
                        .await
                        .map_err(|e| (false, format!("File create failed: {e}")))?
                };

                let mut stream = resp.bytes_stream();
                let mut last_tick: u64 = written;
                while let Some(chunk) = stream.next().await {
                    if cancel_flag.load(Ordering::Relaxed) {
                        drop(file);
                        let _ = tokio::fs::remove_file(&part_path).await;
                        return Err((true, "Cancelled by user".to_string()));
                    }
                    let bytes = chunk.map_err(|e| (false, format!("Stream interrupted: {e}")))?;
                    file.write_all(&bytes)
                        .await
                        .map_err(|e| (false, format!("Disk write failed: {e}")))?;
                    written += bytes.len() as u64;
                    if written.saturating_sub(last_tick) >= 262_144 {
                        last_tick = written;
                        if let Some(j) = downloads.write().await.get_mut(&job_id) {
                            j.downloaded_bytes = written;
                            j.progress = total.map(|t| (written as f32 / t.max(1) as f32).min(1.0)).unwrap_or(0.0);
                        }
                    }
                }
                if cancel_flag.load(Ordering::Relaxed) {
                    drop(file);
                    let _ = tokio::fs::remove_file(&part_path).await;
                    return Err((true, "Cancelled by user".to_string()));
                }
                file.flush()
                    .await
                    .map_err(|e| (false, format!("Flush failed: {e}")))?;
                drop(file);

                tokio::fs::rename(&part_path, &dest_path)
                    .await
                    .map_err(|e| (false, format!("Finalize rename failed: {e}")))?;

                if let Some(j) = downloads.write().await.get_mut(&job_id) {
                    j.downloaded_bytes = written;
                    j.total_bytes = j.total_bytes.or(Some(written));
                    j.progress = 1.0;
                    j.status = "done".to_string();
                }
                Ok(())
            }
            .await;

            cancel_flags.write().await.remove(&job_id);
            if let Err((was_cancelled, err_msg)) = result {
                if let Some(j) = downloads.write().await.get_mut(&job_id) {
                    j.status = if was_cancelled { "cancelled" } else { "error" }.to_string();
                    j.error = Some(err_msg);
                }
            }
        });

        Ok(job)
    }

    pub async fn list_downloads(&self) -> Vec<HfDownloadJob> {
        let mut items: Vec<HfDownloadJob> = self.downloads.read().await.values().cloned().collect();
        items.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        items
    }

    pub async fn cancel_download(&self, job_id: &str) -> Result<HfDownloadJob, (StatusCode, Value)> {
        if let Some(flag) = self.cancel_flags.read().await.get(job_id).cloned() {
            flag.store(true, Ordering::Relaxed);
        }
        let mut guard = self.downloads.write().await;
        let Some(job) = guard.get_mut(job_id) else {
            return Err(err_json(StatusCode::NOT_FOUND, &format!("HF download job not found: {job_id}")));
        };
        if job.status == "downloading" {
            job.status = "cancelled".to_string();
            job.error = Some("Cancelled by user".to_string());
        }
        Ok(job.clone())
    }
}

pub async fn search_hf_models(
    State(state): State<HfState>,
    Query(q): Query<HfSearchQuery>,
    headers: HeaderMap,
) -> Response {
    let token = headers
        .get("x-hf-token")
        .and_then(|v| v.to_str().ok());
    match state.search_models(&q, token).await {
        Ok(payload) => Json(payload).into_response(),
        Err((status, payload)) => (status, Json(payload)).into_response(),
    }
}

pub async fn list_hf_files(
    State(state): State<HfState>,
    Query(q): Query<HfFilesQuery>,
    headers: HeaderMap,
) -> Response {
    let token = headers
        .get("x-hf-token")
        .and_then(|v| v.to_str().ok());
    match state.list_files(&q.repo_id, q.revision.as_deref(), token).await {
        Ok(payload) => Json(payload).into_response(),
        Err((status, payload)) => (status, Json(payload)).into_response(),
    }
}

pub async fn start_hf_download(
    State(state): State<HfState>,
    Json(req): Json<HfDownloadReq>,
) -> Response {
    match state.start_download(req).await {
        Ok(job) => (StatusCode::ACCEPTED, Json(job)).into_response(),
        Err((status, payload)) => (status, Json(payload)).into_response(),
    }
}

pub async fn list_hf_downloads(State(state): State<HfState>) -> Response {
    let items = state.list_downloads().await;
    Json(json!({ "downloads": items })).into_response()
}

pub async fn cancel_hf_download(
    State(state): State<HfState>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    match state.cancel_download(&job_id).await {
        Ok(job) => (StatusCode::OK, Json(job)).into_response(),
        Err((status, payload)) => (status, Json(payload)).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_hf_repo_ids() {
        assert_eq!(
            validate_repo_id("black-forest-labs/FLUX.1-dev").unwrap(),
            "black-forest-labs/FLUX.1-dev"
        );
        assert_eq!(
            validate_repo_id("city96/FLUX.1-dev-gguf").unwrap(),
            "city96/FLUX.1-dev-gguf"
        );
        assert!(validate_repo_id("single_segment").is_err());
        assert!(validate_repo_id("a/b/c").is_err());
        assert!(validate_repo_id("../evil/repo").is_err());
        assert!(validate_repo_id("owner/repo?foo=1").is_err());
    }

    #[test]
    fn validates_hf_file_paths() {
        let (p, name) = validate_hf_file_path("unet/flux1-dev-Q4_K_S.gguf").unwrap();
        assert_eq!(p, "unet/flux1-dev-Q4_K_S.gguf");
        assert_eq!(name, "flux1-dev-Q4_K_S.gguf");

        assert!(validate_hf_file_path("/etc/passwd.safetensors").is_err());
        assert!(validate_hf_file_path("../secret.safetensors").is_err());
        assert!(validate_hf_file_path("README.md").is_err());
    }

    #[test]
    fn maps_hf_model_types_to_folders() {
        assert_eq!(target_subdir("LORA"), "Lora");
        assert_eq!(target_subdir("unet"), "unet");
        assert_eq!(target_subdir("text_encoder"), "clip");
        assert_eq!(target_subdir("shared"), "shared");
        assert_eq!(target_subdir("VAE"), "VAE");
        assert_eq!(target_subdir("Upscaler"), "ESRGAN");
        assert_eq!(target_subdir("Checkpoint"), "Stable-diffusion");
    }
}
