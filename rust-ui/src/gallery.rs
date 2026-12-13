use axum::{
    body::Body,
    extract::{Path as AxumPath, Query, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::HashMap,
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::UNIX_EPOCH,
};
use walkdir::WalkDir;

pub type GalleryCache = Arc<Mutex<HashMap<PathBuf, (u64, GalleryItem)>>>;

#[derive(Clone)]
pub struct GalleryState {
    pub outputs_dir: PathBuf,
    pub cache: GalleryCache,
}

impl GalleryState {
    pub fn new(outputs_dir: PathBuf) -> Self {
        Self {
            outputs_dir,
            cache: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct GalleryQuery {
    pub q: Option<String>,
    pub page: Option<usize>,
    pub limit: Option<usize>,
}

#[derive(Debug, Serialize, Clone)]
pub struct GalleryItem {
    pub filename: String,
    pub rel_path: String,
    pub size_bytes: u64,
    pub modified_epoch: u64,
    pub prompt: String,
    pub parameters: Option<String>,
    pub meta: Option<Value>,
}

#[derive(Debug, Serialize)]
pub struct GalleryResponse {
    pub items: Vec<GalleryItem>,
    pub total: usize,
    pub page: usize,
    pub limit: usize,
}

pub fn extract_png_metadata(path: &Path) -> (Option<String>, Option<Value>) {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(_) => return (None, None),
    };
    let decoder = png::Decoder::new(BufReader::new(file));
    let reader = match decoder.read_info() {
        Ok(r) => r,
        Err(_) => return (None, None),
    };
    let info = reader.info();
    let mut parameters: Option<String> = None;
    let mut meta_json: Option<Value> = None;

    for chunk in &info.uncompressed_latin1_text {
        if chunk.keyword == "parameters" {
            parameters = Some(chunk.text.clone());
        } else if chunk.keyword == "arc_forge_meta" {
            if let Ok(v) = serde_json::from_str::<Value>(&chunk.text) {
                meta_json = Some(v);
            }
        }
    }

    for chunk in &info.utf8_text {
        if chunk.keyword == "parameters" && parameters.is_none() {
            if let Ok(t) = chunk.get_text() {
                parameters = Some(t);
            }
        } else if chunk.keyword == "arc_forge_meta" && meta_json.is_none() {
            if let Ok(t) = chunk.get_text() {
                if let Ok(v) = serde_json::from_str::<Value>(&t) {
                    meta_json = Some(v);
                }
            }
        }
    }

    (parameters, meta_json)
}

fn is_image_ext(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "webp")
    )
}

fn is_hidden_or_cache(entry: &walkdir::DirEntry) -> bool {
    entry
        .file_name()
        .to_str()
        .map(|s| s.starts_with('.'))
        .unwrap_or(false)
}

pub fn scan_gallery(
    outputs_dir: &Path,
    cache: Option<&GalleryCache>,
    query: &str,
    page: usize,
    limit: usize,
) -> GalleryResponse {
    if !outputs_dir.exists() {
        return GalleryResponse {
            items: Vec::new(),
            total: 0,
            page,
            limit,
        };
    }

    let q_lower = query.trim().to_ascii_lowercase();
    let mut items: Vec<GalleryItem> = Vec::new();
    let mut seen_paths: Vec<PathBuf> = Vec::new();

    for entry in WalkDir::new(outputs_dir)
        .into_iter()
        .filter_entry(|e| e.depth() == 0 || !is_hidden_or_cache(e))
        .filter_map(|e| e.ok())
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path().to_path_buf();
        if !is_image_ext(&path) {
            continue;
        }
        let rel = match path.strip_prefix(outputs_dir) {
            Ok(p) => p.to_string_lossy().replace('\\', "/"),
            Err(_) => continue,
        };
        let filename = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| rel.clone());

        let meta_fs = entry.metadata().ok();
        let size_bytes = meta_fs.as_ref().map(|m| m.len()).unwrap_or(0);
        let modified_epoch = meta_fs
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);

        seen_paths.push(path.clone());

        let cached_item = cache.and_then(|c| {
            let guard = c.lock().ok()?;
            let (prev_mtime, prev_item) = guard.get(&path)?;
            if *prev_mtime == modified_epoch && prev_item.size_bytes == size_bytes {
                Some(prev_item.clone())
            } else {
                None
            }
        });

        let item = if let Some(hit) = cached_item {
            hit
        } else {
            let (parameters, meta) = if path
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.eq_ignore_ascii_case("png"))
                .unwrap_or(false)
            {
                extract_png_metadata(&path)
            } else {
                (None, None)
            };

            let prompt = meta
                .as_ref()
                .and_then(|v| v.get("prompt"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .or_else(|| {
                    parameters
                        .as_ref()
                        .and_then(|p| p.lines().next())
                        .map(|s| s.to_string())
                })
                .unwrap_or_default();

            let fresh = GalleryItem {
                filename: filename.clone(),
                rel_path: rel.clone(),
                size_bytes,
                modified_epoch,
                prompt,
                parameters,
                meta,
            };
            if let Some(c) = cache {
                if let Ok(mut guard) = c.lock() {
                    guard.insert(path, (modified_epoch, fresh.clone()));
                }
            }
            fresh
        };

        if !q_lower.is_empty() {
            let meta_str = item.meta.as_ref().map(|v| v.to_string()).unwrap_or_default();
            let params_str = item.parameters.as_deref().unwrap_or("");
            let haystack = format!(
                "{}\n{}\n{}\n{}\n{}",
                item.filename, item.rel_path, item.prompt, params_str, meta_str
            )
            .to_ascii_lowercase();
            if !haystack.contains(&q_lower) {
                continue;
            }
        }

        items.push(item);
    }

    if let Some(c) = cache {
        if let Ok(mut guard) = c.lock() {
            guard.retain(|k, _| seen_paths.contains(k));
        }
    }

    items.sort_by(|a, b| {
        b.modified_epoch
            .cmp(&a.modified_epoch)
            .then_with(|| b.filename.cmp(&a.filename))
    });

    let total = items.len();
    let safe_limit = limit.clamp(1, 200);
    let safe_page = page.max(1);
    let start = (safe_page - 1) * safe_limit;
    let paged = if start < total {
        items.into_iter().skip(start).take(safe_limit).collect()
    } else {
        Vec::new()
    };

    GalleryResponse {
        items: paged,
        total,
        page: safe_page,
        limit: safe_limit,
    }
}

pub fn resolve_safe_path(root: &Path, rel_path: &str) -> Result<PathBuf, StatusCode> {
    if rel_path.contains('\0') || rel_path.starts_with('/') || rel_path.starts_with('\\') {
        return Err(StatusCode::BAD_REQUEST);
    }
    let root_canon = std::fs::canonicalize(root).map_err(|_| StatusCode::NOT_FOUND)?;
    let joined = root_canon.join(rel_path);
    let target_canon = std::fs::canonicalize(&joined).map_err(|_| StatusCode::NOT_FOUND)?;
    if !target_canon.starts_with(&root_canon) || !target_canon.is_file() {
        return Err(StatusCode::FORBIDDEN);
    }
    Ok(target_canon)
}

pub fn get_or_create_thumbnail(outputs_dir: &Path, source_path: &Path, rel_path: &str) -> Option<PathBuf> {
    let thumb_rel = format!("{rel_path}.jpg");
    let thumb_path = outputs_dir.join(".cache").join("thumbs").join(thumb_rel);
    if thumb_path.is_file() {
        let src_mtime = std::fs::metadata(source_path).and_then(|m| m.modified()).ok();
        let th_mtime = std::fs::metadata(&thumb_path).and_then(|m| m.modified()).ok();
        if let (Some(sm), Some(tm)) = (src_mtime, th_mtime) {
            if tm >= sm {
                return Some(thumb_path);
            }
        }
    }
    if let Some(parent) = thumb_path.parent() {
        std::fs::create_dir_all(parent).ok()?;
    }
    let img = image::open(source_path).ok()?;
    let thumb = img.thumbnail(320, 320);
    thumb.to_rgb8().save_with_format(&thumb_path, image::ImageFormat::Jpeg).ok()?;
    Some(thumb_path)
}

pub async fn list_images(
    State(state): State<GalleryState>,
    Query(q): Query<GalleryQuery>,
) -> Json<GalleryResponse> {
    let query = q.q.unwrap_or_default();
    let page = q.page.unwrap_or(1);
    let limit = q.limit.unwrap_or(60);
    let root = state.outputs_dir.clone();
    let cache = state.cache.clone();
    let resp = tokio::task::spawn_blocking(move || scan_gallery(&root, Some(&cache), &query, page, limit))
        .await
        .unwrap_or(GalleryResponse {
            items: Vec::new(),
            total: 0,
            page,
            limit,
        });
    Json(resp)
}

pub async fn serve_image(
    State(state): State<GalleryState>,
    AxumPath(rel_path): AxumPath<String>,
) -> Response {
    let target = match resolve_safe_path(&state.outputs_dir, &rel_path) {
        Ok(p) => p,
        Err(code) => return (code, "Invalid or missing image path").into_response(),
    };
    let bytes = match tokio::fs::read(&target).await {
        Ok(b) => b,
        Err(_) => return (StatusCode::NOT_FOUND, "Unable to read image").into_response(),
    };
    let mime = mime_guess::from_path(&target).first_or_octet_stream();
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, mime.as_ref().to_string())],
        Body::from(bytes),
    )
        .into_response()
}

pub async fn serve_thumbnail(
    State(state): State<GalleryState>,
    AxumPath(rel_path): AxumPath<String>,
) -> Response {
    let target = match resolve_safe_path(&state.outputs_dir, &rel_path) {
        Ok(p) => p,
        Err(code) => return (code, "Invalid or missing image path").into_response(),
    };
    let out_dir = state.outputs_dir.clone();
    let rel_clone = rel_path.clone();
    let target_clone = target.clone();
    let thumb_opt = tokio::task::spawn_blocking(move || {
        get_or_create_thumbnail(&out_dir, &target_clone, &rel_clone)
    })
    .await
    .ok()
    .flatten();

    let serve_path = thumb_opt.unwrap_or(target);
    let bytes = match tokio::fs::read(&serve_path).await {
        Ok(b) => b,
        Err(_) => return (StatusCode::NOT_FOUND, "Unable to read thumbnail").into_response(),
    };
    let mime = mime_guess::from_path(&serve_path).first_or_octet_stream();
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, mime.as_ref().to_string()),
            (header::CACHE_CONTROL, "public, max-age=3600".to_string()),
        ],
        Body::from(bytes),
    )
        .into_response()
}

pub async fn delete_image_file(
    state: &GalleryState,
    rel_path: &str,
) -> Result<String, (StatusCode, String)> {
    let target = resolve_safe_path(&state.outputs_dir, rel_path)
        .map_err(|code| (code, "Invalid or missing image path".to_string()))?;
    if let Ok(mut guard) = state.cache.lock() {
        guard.remove(&target);
    }
    let thumb_path = state
        .outputs_dir
        .join(".cache")
        .join("thumbs")
        .join(format!("{rel_path}.jpg"));
    let _ = tokio::fs::remove_file(&thumb_path).await;
    tokio::fs::remove_file(&target)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Delete failed: {e}")))?;
    Ok(rel_path.to_string())
}

pub async fn delete_image(
    State(state): State<GalleryState>,
    AxumPath(rel_path): AxumPath<String>,
) -> Response {
    match delete_image_file(&state, &rel_path).await {
        Ok(deleted) => Json(serde_json::json!({"deleted": deleted})).into_response(),
        Err((code, msg)) => (code, msg).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufWriter;

    fn write_test_png(path: &Path, w_px: u32, h_px: u32, prompt: &str, lora: &str) {
        let file = File::create(path).unwrap();
        let w = BufWriter::new(file);
        let mut encoder = png::Encoder::new(w, w_px, h_px);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .add_text_chunk("parameters".to_string(), format!("{prompt} <lora:{lora}:0.8>"))
            .unwrap();
        encoder
            .add_text_chunk(
                "arc_forge_meta".to_string(),
                serde_json::json!({"prompt": prompt, "loras": [{"name": lora, "weight": 0.8}]}).to_string(),
            )
            .unwrap();
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&vec![200u8; (w_px * h_px * 3) as usize]).unwrap();
    }

    #[test]
    fn extracts_png_metadata_caches_and_generates_thumbnails() {
        let tmp = std::env::temp_dir().join(format!("arc_forge_gal_{}", std::process::id()));
        let sub = tmp.join("2026-12-08");
        std::fs::create_dir_all(&sub).unwrap();
        let p1 = sub.join("cat.png");
        let p2 = sub.join("city.png");
        write_test_png(&p1, 640, 640, "cyberpunk cat", "neon_style");
        write_test_png(&p2, 64, 64, "brutalist city", "arch_v2");

        let cache: GalleryCache = Arc::new(Mutex::new(HashMap::new()));
        let all = scan_gallery(&tmp, Some(&cache), "", 1, 20);
        assert_eq!(all.total, 2);
        assert_eq!(cache.lock().unwrap().len(), 2);

        // Generate thumbnail for 640x640 image and confirm .cache/ is excluded from subsequent scans
        let thumb = get_or_create_thumbnail(&tmp, &p1, "2026-12-08/cat.png").unwrap();
        assert!(thumb.is_file());
        let thumb_dim = image::image_dimensions(&thumb).unwrap();
        assert_eq!(thumb_dim, (320, 320));

        let filtered = scan_gallery(&tmp, Some(&cache), "neon_style", 1, 20);
        assert_eq!(filtered.total, 1);
        assert_eq!(filtered.items[0].filename, "cat.png");
        assert_eq!(filtered.items[0].prompt, "cyberpunk cat");

        // Path traversal must be rejected
        assert_eq!(resolve_safe_path(&tmp, "../Cargo.toml"), Err(StatusCode::NOT_FOUND));
        assert_eq!(resolve_safe_path(&tmp, "/etc/passwd"), Err(StatusCode::BAD_REQUEST));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
