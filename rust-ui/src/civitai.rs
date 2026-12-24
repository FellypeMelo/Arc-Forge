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

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct CivitaiState {
    pub client: Client,
    pub models_dir: PathBuf,
    pub secrets: SecretStore,
    pub downloads: Arc<RwLock<HashMap<String, DownloadJob>>>,
    pub cancel_flags: Arc<RwLock<HashMap<String, Arc<AtomicBool>>>>,
}

impl CivitaiState {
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

    pub fn resolve_key(&self, explicit: Option<&str>) -> Option<String> {
        if let Some(k) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            return Some(k.to_string());
        }
        self.secrets
            .civitai_api_key()
            .or_else(|| resolve_api_key(None))
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct DownloadJob {
    pub id: String,
    pub source: String,
    pub version_id: u64,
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
pub struct CivitaiModelsQuery {
    pub source: Option<String>,
    pub query: Option<String>,
    pub types: Option<String>,
    pub base_models: Option<String>,
    pub tag: Option<String>,
    pub sort: Option<String>,
    pub page: Option<u32>,
    pub cursor: Option<String>,
    pub limit: Option<u32>,
    pub nsfw: Option<String>,
}

#[derive(Deserialize)]
pub struct CivitaiModelDetailQuery {
    pub source: Option<String>,
    pub compact: Option<bool>,
}

#[derive(Deserialize)]
pub struct CivitaiDownloadReq {
    pub source: Option<String>,
    pub version_id: u64,
    pub filename: String,
    pub model_type: Option<String>,
    pub download_url: Option<String>,
    pub api_key: Option<String>,
    pub overwrite: Option<bool>,
}

pub fn resolve_api_key(explicit: Option<&str>) -> Option<String> {
    if let Some(k) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(k.to_string());
    }
    std::env::var("CIVITAI_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn resolve_host(source: &str) -> Result<&'static str, &'static str> {
    match source.trim().to_ascii_lowercase().as_str() {
        "" | "com" | "civitai.com" => Ok("civitai.com"),
        "red" | "civitai.red" => Ok("civitai.red"),
        _ => Err("Only civitai.com and civitai.red are allowed"),
    }
}

pub fn sanitize_filename(raw: &str) -> Result<String, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        return Err("Invalid filename");
    }
    let name = Path::new(trimmed)
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("Invalid filename")?
        .to_string();
    let lower = name.to_ascii_lowercase();
    let allowed = [".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".bin"];
    if !allowed.iter().any(|ext| lower.ends_with(ext)) {
        return Err("Unsupported file extension");
    }
    Ok(name)
}

pub fn target_subdir(model_type: &str) -> &'static str {
    match model_type.trim().to_ascii_lowercase().as_str() {
        "lora" | "locon" | "dora" => "Lora",
        "textualinversion" | "embedding" | "embeddings" => "embeddings",
        "upscaler" => "ESRGAN",
        "vae" => "VAE",
        _ => "Stable-diffusion",
    }
}

pub fn strip_html_summary(html: &str, max_chars: usize) -> Option<String> {
    if html.trim().is_empty() {
        return None;
    }
    let mut out = String::with_capacity(html.len().min(max_chars * 2));
    let mut in_tag = false;
    for ch in html.chars() {
        match ch {
            '<' => {
                in_tag = true;
                if !out.ends_with(' ') {
                    out.push(' ');
                }
            }
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    let decoded = out
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ");
    let collapsed: String = decoded.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return None;
    }
    let count = collapsed.chars().count();
    if count <= max_chars {
        Some(collapsed)
    } else {
        let head: String = collapsed.chars().take(max_chars.saturating_sub(1)).collect();
        Some(format!("{}…", head.trim_end()))
    }
}

pub fn compact_civitai_model(item: &Value) -> Value {
    let tags: Vec<Value> = item
        .get("tags")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().take(10).cloned().collect())
        .unwrap_or_default();

    let stats = item.get("stats");
    let downloads = stats
        .and_then(|s| s.get("downloadCount"))
        .cloned()
        .unwrap_or(Value::Null);
    let rating = stats
        .and_then(|s| s.get("rating"))
        .cloned()
        .unwrap_or(Value::Null);
    let creator = item
        .pointer("/creator/username")
        .cloned()
        .unwrap_or(Value::Null);
    let description_text = item
        .get("description")
        .and_then(|v| v.as_str())
        .and_then(|s| strip_html_summary(s, 480))
        .map(Value::String)
        .unwrap_or(Value::Null);

    let versions: Vec<Value> = item
        .get("modelVersions")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .take(5)
                .map(|ver| {
                    let preview_url = ver
                        .get("images")
                        .and_then(|imgs| imgs.as_array())
                        .and_then(|imgs| {
                            imgs.iter()
                                .find(|im| {
                                    let is_video = im.get("type").and_then(|t| t.as_str()) == Some("video");
                                    let url_ok = im
                                        .get("url")
                                        .and_then(|u| u.as_str())
                                        .map(|s| !s.ends_with(".mp4") && !s.ends_with(".webm"))
                                        .unwrap_or(false);
                                    !is_video && url_ok
                                })
                                .or_else(|| imgs.first())
                        })
                        .and_then(|im| im.get("url"))
                        .cloned()
                        .unwrap_or(Value::Null);

                    let files: Vec<Value> = ver
                        .get("files")
                        .and_then(|f| f.as_array())
                        .map(|f_arr| {
                            f_arr
                                .iter()
                                .map(|f| {
                                    let size_mb = f
                                        .get("sizeKB")
                                        .and_then(|kb| kb.as_f64())
                                        .map(|kb| (kb / 1024.0 * 100.0).round() / 100.0);
                                    let sha256 = f
                                        .get("hashes")
                                        .and_then(|h| h.get("SHA256"))
                                        .cloned()
                                        .unwrap_or(Value::Null);
                                    json!({
                                        "filename": f.get("name").cloned().unwrap_or(Value::Null),
                                        "primary": f.get("primary").and_then(|b| b.as_bool()).unwrap_or(false),
                                        "size_mb": size_mb,
                                        "sha256": sha256,
                                        "download_url": f.get("downloadUrl").cloned().unwrap_or(Value::Null),
                                        "format": f.pointer("/metadata/format").cloned().unwrap_or(Value::Null),
                                        "fp": f.pointer("/metadata/fp").cloned().unwrap_or(Value::Null),
                                        "size": f.pointer("/metadata/size").cloned().unwrap_or(Value::Null),
                                    })
                                })
                                .collect()
                        })
                        .unwrap_or_default();

                    json!({
                        "version_id": ver.get("id").cloned().unwrap_or(Value::Null),
                        "name": ver.get("name").cloned().unwrap_or(Value::Null),
                        "base_model": ver.get("baseModel").cloned().unwrap_or(Value::Null),
                        "trained_words": ver.get("trainedWords").cloned().unwrap_or_else(|| json!([])),
                        "preview_url": preview_url,
                        "files": files,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    json!({
        "id": item.get("id").cloned().unwrap_or(Value::Null),
        "name": item.get("name").cloned().unwrap_or(Value::Null),
        "type": item.get("type").cloned().unwrap_or(Value::Null),
        "nsfw": item.get("nsfw").and_then(|b| b.as_bool()).unwrap_or(false),
        "creator": creator,
        "description_text": description_text,
        "tags": tags,
        "downloads": downloads,
        "rating": rating,
        "versions": versions,
    })
}

pub fn compact_civitai_items(items: &[Value]) -> Vec<Value> {
    items.iter().map(compact_civitai_model).collect()
}

fn err_json(status: StatusCode, msg: &str, open_url: Option<&str>) -> (StatusCode, Value) {
    match open_url {
        Some(url) => (status, json!({ "error": msg, "open_url": url })),
        None => (status, json!({ "error": msg })),
    }
}

pub fn extract_upstream_error(body: &str) -> Option<String> {
    let parsed = serde_json::from_str::<Value>(body).ok()?;
    let raw = parsed
        .get("message")
        .and_then(Value::as_str)
        .or_else(|| parsed.get("error").and_then(Value::as_str))
        .or_else(|| parsed.pointer("/error/message").and_then(Value::as_str))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let truncated: String = trimmed.chars().take(240).collect();
    Some(truncated)
}

pub fn extract_next_cursor(parsed: &Value) -> Option<String> {
    match parsed.pointer("/metadata/nextCursor") {
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        }
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    }
}

pub fn build_search_params(q: &CivitaiModelsQuery) -> Vec<(&'static str, String)> {
    let limit = q.limit.unwrap_or(20).clamp(1, 50);
    let sort = q
        .sort
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Most Downloaded");
    let query_str = q.query.as_deref().unwrap_or("").trim();
    let cursor_str = q.cursor.as_deref().map(str::trim).filter(|s| !s.is_empty());

    let mut params: Vec<(&'static str, String)> = vec![
        ("limit", limit.to_string()),
        ("sort", sort.to_string()),
    ];
    if !query_str.is_empty() {
        params.push(("query", query_str.to_string()));
    }
    if let Some(cursor) = cursor_str {
        params.push(("cursor", cursor.to_string()));
    } else if query_str.is_empty() {
        if let Some(page) = q.page.filter(|&p| p > 1) {
            params.push(("page", page.to_string()));
        }
    }
    if let Some(t) = q.types.as_deref().map(str::trim).filter(|s| !s.is_empty() && *s != "All") {
        params.push(("types", t.to_string()));
    }
    if let Some(bm) = q.base_models.as_deref().map(str::trim).filter(|s| !s.is_empty() && *s != "All") {
        params.push(("baseModels", bm.to_string()));
    }
    if let Some(tag) = q.tag.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        params.push(("tag", tag.to_string()));
    }
    if let Some(n) = q.nsfw.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        params.push(("nsfw", n.to_string()));
    }
    params
}

pub fn resolve_download_url(
    host: &str,
    version_id: u64,
    download_url: Option<&str>,
) -> Result<String, &'static str> {
    let Some(raw) = download_url.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(format!("https://{host}/api/download/models/{version_id}"));
    };
    let parsed = reqwest::Url::parse(raw).map_err(|_| "Invalid Civitai download URL")?;
    if parsed.scheme() != "https" {
        return Err("Invalid Civitai download URL");
    }
    match parsed.host_str() {
        Some("civitai.com") | Some("civitai.red") => {}
        _ => return Err("Invalid Civitai download URL"),
    }
    if !parsed.path().starts_with("/api/download/models/") {
        return Err("Invalid Civitai download URL");
    }
    Ok(parsed.to_string())
}

pub fn part_file_path(dest_dir: &Path, filename: &str) -> PathBuf {
    dest_dir.join(format!("{filename}.part"))
}

impl CivitaiState {
    async fn fetch_civitai_json(
        &self,
        host: &str,
        url: &str,
        params: &[(&str, String)],
        api_key: Option<&str>,
        open_url: &str,
    ) -> Result<Value, (StatusCode, Value)> {
        let mut req = self.client.get(url);
        if !params.is_empty() {
            req = req.query(params);
        }
        if let Some(key) = self.resolve_key(api_key) {
            req = req.bearer_auth(key);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| err_json(StatusCode::BAD_GATEWAY, &format!("Could not reach {host}: {e}"), Some(open_url)))?;

        let status = resp.status();
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        let body = resp.text().await.map_err(|e| {
            err_json(
                StatusCode::BAD_GATEWAY,
                &format!("Failed reading {host} response: {e}"),
                Some(open_url),
            )
        })?;

        if !status.is_success() || content_type.contains("text/html") || body.trim_start().starts_with('<') {
            let detail = extract_upstream_error(&body);
            let hint = if status.as_u16() == 403 || status.as_u16() == 429 || content_type.contains("text/html") || body.trim_start().starts_with('<') {
                match detail {
                    Some(d) => format!("{host} returned HTTP {status} ({d}). Open the site directly or add a Civitai API key."),
                    None => format!("{host} returned HTTP {status} (rate limit or browser verification). Open the site directly or add a Civitai API key."),
                }
            } else if let Some(d) = detail {
                format!("{host} returned HTTP {status}: {d}")
            } else {
                format!("{host} returned HTTP {status}.")
            };
            return Err(err_json(StatusCode::BAD_GATEWAY, &hint, Some(open_url)));
        }

        serde_json::from_str::<Value>(&body).map_err(|e| {
            err_json(
                StatusCode::BAD_GATEWAY,
                &format!("Invalid JSON from {host}: {e}"),
                Some(open_url),
            )
        })
    }

    pub async fn search_models(
        &self,
        q: &CivitaiModelsQuery,
        api_key: Option<&str>,
    ) -> Result<Value, (StatusCode, Value)> {
        let host = resolve_host(q.source.as_deref().unwrap_or("civitai.com"))
            .map_err(|e| err_json(StatusCode::BAD_REQUEST, e, None))?;

        let query_str = q.query.as_deref().unwrap_or("").trim();
        let open_url = if query_str.is_empty() {
            format!("https://{host}/models")
        } else {
            format!("https://{host}/search/models?query={}", url_encode(query_str))
        };

        let params = build_search_params(q);
        let api_url = format!("https://{host}/api/v1/models");
        let parsed = self
            .fetch_civitai_json(host, &api_url, &params, api_key, &open_url)
            .await?;
        let next_cursor = extract_next_cursor(&parsed);

        Ok(json!({
            "source": host,
            "open_url": open_url,
            "items": parsed.get("items").cloned().unwrap_or_else(|| json!([])),
            "metadata": parsed.get("metadata").cloned().unwrap_or_else(|| json!({})),
            "next_cursor": next_cursor,
        }))
    }

    pub async fn get_model(
        &self,
        model_id: u64,
        source: Option<&str>,
        api_key: Option<&str>,
        compact: bool,
    ) -> Result<Value, (StatusCode, Value)> {
        if model_id == 0 {
            return Err(err_json(StatusCode::BAD_REQUEST, "Invalid model_id", None));
        }
        let host = resolve_host(source.unwrap_or("civitai.com"))
            .map_err(|e| err_json(StatusCode::BAD_REQUEST, e, None))?;
        let open_url = format!("https://{host}/models/{model_id}");
        let api_url = format!("https://{host}/api/v1/models/{model_id}");
        let parsed = self
            .fetch_civitai_json(host, &api_url, &[], api_key, &open_url)
            .await?;
        let model = if compact {
            compact_civitai_model(&parsed)
        } else {
            parsed
        };
        Ok(json!({
            "source": host,
            "open_url": open_url,
            "model": model,
        }))
    }

    pub async fn start_download(
        &self,
        req: CivitaiDownloadReq,
    ) -> Result<DownloadJob, (StatusCode, Value)> {
        let host = resolve_host(req.source.as_deref().unwrap_or("civitai.com"))
            .map_err(|e| err_json(StatusCode::BAD_REQUEST, e, None))?
            .to_string();
        let filename = sanitize_filename(&req.filename)
            .map_err(|e| err_json(StatusCode::BAD_REQUEST, e, None))?;
        if req.version_id == 0 {
            return Err(err_json(StatusCode::BAD_REQUEST, "Invalid version_id", None));
        }
        let download_url = resolve_download_url(&host, req.version_id, req.download_url.as_deref())
            .map_err(|e| err_json(StatusCode::BAD_REQUEST, e, None))?;

        let subdir = target_subdir(req.model_type.as_deref().unwrap_or("Checkpoint")).to_string();
        let dest_dir = self.models_dir.join(&subdir);
        tokio::fs::create_dir_all(&dest_dir)
            .await
            .map_err(|e| err_json(StatusCode::INTERNAL_SERVER_ERROR, &format!("Failed creating model dir: {e}"), None))?;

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

        let job_id = format!("civ-{}", NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed));
        let job = DownloadJob {
            id: job_id.clone(),
            source: host.clone(),
            version_id: req.version_id,
            filename: filename.clone(),
            target_path: dest_path.to_string_lossy().to_string(),
            subdir: subdir.clone(),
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
        let api_key = self.resolve_key(req.api_key.as_deref());

        tokio::spawn(async move {
            let part_path = part_file_path(&dest_dir, &filename);
            let existing_len = tokio::fs::metadata(&part_path)
                .await
                .map(|m| m.len())
                .unwrap_or(0);

            let mut http_req = client.get(&download_url);
            if let Some(ref key) = api_key {
                http_req = http_req.bearer_auth(key);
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
                    let err_body = resp.text().await.unwrap_or_default();
                    let detail = extract_upstream_error(&err_body);
                    let msg = match detail {
                        Some(d) => format!("Download rejected by {host} (HTTP {status}): {d}"),
                        None => format!("Download rejected by {host} (HTTP {status}). Check API key or open in browser."),
                    };
                    return Err((false, msg));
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

    pub async fn cancel_download(&self, job_id: &str) -> Result<DownloadJob, (StatusCode, Value)> {
        if let Some(flag) = self.cancel_flags.read().await.get(job_id).cloned() {
            flag.store(true, Ordering::Relaxed);
        }
        let mut guard = self.downloads.write().await;
        let Some(job) = guard.get_mut(job_id) else {
            return Err(err_json(StatusCode::NOT_FOUND, &format!("Download job not found: {job_id}"), None));
        };
        if job.status == "downloading" {
            job.status = "cancelled".to_string();
            job.error = Some("Cancelled by user".to_string());
        }
        Ok(job.clone())
    }

    pub async fn list_downloads(&self) -> Vec<DownloadJob> {
        let mut items: Vec<DownloadJob> = self.downloads.read().await.values().cloned().collect();
        items.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        items
    }
}

pub async fn list_civitai_models(
    State(state): State<CivitaiState>,
    Query(q): Query<CivitaiModelsQuery>,
    headers: HeaderMap,
) -> Response {
    let api_key = headers
        .get("x-civitai-api-key")
        .and_then(|v| v.to_str().ok());
    match state.search_models(&q, api_key).await {
        Ok(payload) => Json(payload).into_response(),
        Err((status, payload)) => (status, Json(payload)).into_response(),
    }
}

pub async fn get_civitai_model(
    State(state): State<CivitaiState>,
    AxumPath(model_id): AxumPath<u64>,
    Query(q): Query<CivitaiModelDetailQuery>,
    headers: HeaderMap,
) -> Response {
    let api_key = headers
        .get("x-civitai-api-key")
        .and_then(|v| v.to_str().ok());
    match state
        .get_model(model_id, q.source.as_deref(), api_key, q.compact.unwrap_or(false))
        .await
    {
        Ok(payload) => Json(payload).into_response(),
        Err((status, payload)) => (status, Json(payload)).into_response(),
    }
}

pub async fn start_civitai_download(
    State(state): State<CivitaiState>,
    headers: HeaderMap,
    Json(mut req): Json<CivitaiDownloadReq>,
) -> Response {
    if req.api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()).is_none() {
        req.api_key = headers
            .get("x-civitai-api-key")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());
    }
    match state.start_download(req).await {
        Ok(job) => (StatusCode::ACCEPTED, Json(job)).into_response(),
        Err((status, payload)) => (status, Json(payload)).into_response(),
    }
}

pub async fn cancel_civitai_download(
    State(state): State<CivitaiState>,
    AxumPath(job_id): AxumPath<String>,
) -> Response {
    match state.cancel_download(&job_id).await {
        Ok(job) => (StatusCode::OK, Json(job)).into_response(),
        Err((status, payload)) => (status, Json(payload)).into_response(),
    }
}

pub async fn list_civitai_downloads(State(state): State<CivitaiState>) -> Response {
    let items = state.list_downloads().await;
    Json(json!({ "downloads": items })).into_response()
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_only_allowed_civitai_hosts() {
        assert_eq!(resolve_host("civitai.com").unwrap(), "civitai.com");
        assert_eq!(resolve_host("com").unwrap(), "civitai.com");
        assert_eq!(resolve_host("civitai.red").unwrap(), "civitai.red");
        assert_eq!(resolve_host("red").unwrap(), "civitai.red");
        assert!(resolve_host("evil.example.com").is_err());
        assert!(resolve_host("http://127.0.0.1").is_err());
    }

    #[test]
    fn sanitizes_filenames_and_rejects_traversal() {
        assert_eq!(sanitize_filename("flux_lora_v1.safetensors").unwrap(), "flux_lora_v1.safetensors");
        assert_eq!(sanitize_filename("4x_ultrasharp.pth").unwrap(), "4x_ultrasharp.pth");
        assert!(sanitize_filename("../evil.safetensors").is_err());
        assert!(sanitize_filename("sub/dir.safetensors").is_err());
        assert!(sanitize_filename("script.exe").is_err());
        assert!(sanitize_filename("").is_err());
    }

    #[test]
    fn maps_model_types_to_expected_folders() {
        assert_eq!(target_subdir("LORA"), "Lora");
        assert_eq!(target_subdir("LoCon"), "Lora");
        assert_eq!(target_subdir("TextualInversion"), "embeddings");
        assert_eq!(target_subdir("embedding"), "embeddings");
        assert_eq!(target_subdir("Upscaler"), "ESRGAN");
        assert_eq!(target_subdir("VAE"), "VAE");
        assert_eq!(target_subdir("Checkpoint"), "Stable-diffusion");
    }

    #[test]
    fn compacts_civitai_model_preserving_triggers_and_sha256() {
        let raw = json!({
            "id": 12345,
            "name": "CyberNeon Style",
            "type": "LORA",
            "nsfw": false,
            "description": "<p>Very long HTML description that wastes thousands of tokens</p>",
            "tags": ["sci-fi", "neon"],
            "stats": { "downloadCount": 9876, "rating": 4.95 },
            "modelVersions": [
                {
                    "id": 555,
                    "name": "v2.0",
                    "baseModel": "Flux.1 D",
                    "trainedWords": ["cyberneon", "glowing_visor"],
                    "images": [
                        { "url": "https://cdn.example/video.mp4" },
                        { "url": "https://cdn.example/cover.png" }
                    ],
                    "files": [
                        {
                            "name": "cyberneon_v2.safetensors",
                            "primary": true,
                            "sizeKB": 102400.0,
                            "hashes": { "SHA256": "DEADBEEF1234" }
                        }
                    ]
                }
            ]
        });

        let compact = compact_civitai_model(&raw);
        assert!(compact.get("description").is_none());
        assert_eq!(compact["id"], 12345);
        assert_eq!(compact["downloads"], 9876);
        assert_eq!(compact["versions"][0]["version_id"], 555);
        assert_eq!(compact["versions"][0]["base_model"], "Flux.1 D");
        assert_eq!(compact["versions"][0]["trained_words"], json!(["cyberneon", "glowing_visor"]));
        assert_eq!(compact["versions"][0]["preview_url"], "https://cdn.example/cover.png");
        assert_eq!(compact["versions"][0]["files"][0]["size_mb"], 100.0);
        assert_eq!(compact["versions"][0]["files"][0]["sha256"], "DEADBEEF1234");
    }

    #[test]
    fn resolves_explicit_api_key_over_env() {
        assert_eq!(resolve_api_key(Some("  explicit_key  ")).as_deref(), Some("explicit_key"));
    }

    #[test]
    fn build_search_params_uses_cursor_and_omits_page_with_query() {
        let q = CivitaiModelsQuery {
            query: Some("sdxl".to_string()),
            page: Some(2),
            limit: Some(20),
            sort: Some("Most Downloaded".to_string()),
            ..Default::default()
        };
        let params = build_search_params(&q);
        assert!(params.iter().any(|(k, v)| *k == "query" && v == "sdxl"));
        assert!(!params.iter().any(|(k, _)| *k == "page"));

        let q_cur = CivitaiModelsQuery {
            cursor: Some("123|456".to_string()),
            page: Some(3),
            ..Default::default()
        };
        let cur_params = build_search_params(&q_cur);
        assert!(cur_params.iter().any(|(k, v)| *k == "cursor" && v == "123|456"));
        assert!(!cur_params.iter().any(|(k, _)| *k == "page"));

        let q_default = CivitaiModelsQuery {
            page: Some(1),
            ..Default::default()
        };
        let def_params = build_search_params(&q_default);
        assert!(!def_params.iter().any(|(k, _)| *k == "page"));
    }

    #[test]
    fn extracts_upstream_error_messages_and_ignores_html() {
        assert_eq!(
            extract_upstream_error(r#"{"error":"Unauthorized","message":"Login required"}"#).as_deref(),
            Some("Login required")
        );
        assert_eq!(
            extract_upstream_error(r#"{"error":"Cannot use page param with query search."}"#).as_deref(),
            Some("Cannot use page param with query search.")
        );
        assert_eq!(extract_upstream_error("<html><body>Blocked</body></html>"), None);
    }

    #[test]
    fn validates_download_url_against_civitai_hosts() {
        assert_eq!(
            resolve_download_url("civitai.com", 501240, None).unwrap(),
            "https://civitai.com/api/download/models/501240"
        );
        assert_eq!(
            resolve_download_url(
                "civitai.com",
                501240,
                Some("https://civitai.com/api/download/models/501240?fileId=418901"),
            )
            .unwrap(),
            "https://civitai.com/api/download/models/501240?fileId=418901"
        );
        assert!(resolve_download_url("civitai.com", 501240, Some("https://evil.example/file")).is_err());
        assert!(resolve_download_url("civitai.com", 501240, Some("http://civitai.com/api/download/models/1")).is_err());
        assert!(resolve_download_url("civitai.com", 501240, Some("https://civitai.com/models/4201")).is_err());
    }

    #[test]
    fn part_file_path_appends_single_part_suffix() {
        let p = part_file_path(Path::new("models/Stable-diffusion"), "sdxl.safetensors");
        assert_eq!(p, PathBuf::from("models/Stable-diffusion").join("sdxl.safetensors.part"));
    }

    #[test]
    fn strips_html_and_preserves_enriched_compact_fields() {
        assert_eq!(
            strip_html_summary("<p>Use <strong>DPM++ 2M</strong> &amp; 25 steps.</p>", 100).as_deref(),
            Some("Use DPM++ 2M & 25 steps.")
        );
        let raw = json!({
            "id": 99,
            "name": "TestModel",
            "type": "Checkpoint",
            "creator": { "username": "alice" },
            "description": "<p>Sampler: Euler a, CFG 7</p>",
            "modelVersions": [{
                "id": 1001,
                "name": "v1",
                "baseModel": "SDXL 1.0",
                "images": [
                    { "url": "https://cdn.example/clip.mp4", "type": "video" },
                    { "url": "https://cdn.example/still.jpeg", "type": "image" }
                ],
                "files": [{
                    "name": "test_v1.safetensors",
                    "primary": true,
                    "sizeKB": 2048.0,
                    "downloadUrl": "https://civitai.com/api/download/models/1001",
                    "metadata": { "format": "SafeTensor", "fp": "fp16", "size": "pruned" },
                    "hashes": { "SHA256": "ABC" }
                }]
            }]
        });
        let c = compact_civitai_model(&raw);
        assert_eq!(c["creator"], "alice");
        assert_eq!(c["description_text"], "Sampler: Euler a, CFG 7");
        assert_eq!(c["versions"][0]["preview_url"], "https://cdn.example/still.jpeg");
        assert_eq!(c["versions"][0]["files"][0]["format"], "SafeTensor");
        assert_eq!(c["versions"][0]["files"][0]["fp"], "fp16");
        assert_eq!(c["versions"][0]["files"][0]["download_url"], "https://civitai.com/api/download/models/1001");
    }
}
