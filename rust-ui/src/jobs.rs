use crate::proxy::ProxyState;
use axum::{
    extract::{Path as AxumPath, Query, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};
use futures::stream::{self, Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, VecDeque},
    convert::Infallible,
    io::BufRead,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::sync::{broadcast, Notify, RwLock};
use tracing::warn;

static NEXT_JOB_SEQ: AtomicU64 = AtomicU64::new(1);
const MAX_HISTORY_LOAD: usize = 100;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JobRecord {
    pub id: String,
    pub kind: String,   // "generate" | "upscale"
    pub source: String, // "ui" | "mcp" | "api"
    pub status: String, // "queued" | "running" | "done" | "error" | "cancelled"
    pub prompt_preview: String,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
    pub result: Option<Value>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct JobEvent {
    pub event_type: String,
    pub job: JobRecord,
}

#[derive(Default)]
struct JobStore {
    jobs: HashMap<String, JobRecord>,
    payloads: HashMap<String, Value>,
    queue: VecDeque<String>,
    running_id: Option<String>,
    cancel_requested: bool,
}

#[derive(Clone)]
pub struct JobManager {
    store: Arc<RwLock<JobStore>>,
    notify: Arc<Notify>,
    events: broadcast::Sender<JobEvent>,
    proxy: ProxyState,
    outputs_dir: PathBuf,
    history_path: PathBuf,
}

#[derive(Deserialize)]
pub struct EnqueueJobRequest {
    pub kind: Option<String>,
    pub source: Option<String>,
    pub payload: Value,
}

#[derive(Deserialize, Default)]
pub struct ListJobsQuery {
    pub limit: Option<usize>,
}

pub fn is_terminal_status(status: &str) -> bool {
    matches!(status, "done" | "error" | "cancelled")
}

fn to_rel_path(outputs_dir: &Path, path_str: &str) -> Option<String> {
    let p = Path::new(path_str);
    if let Ok(rel) = p.strip_prefix(outputs_dir) {
        return Some(rel.to_string_lossy().replace('\\', "/"));
    }
    let root_canon = std::fs::canonicalize(outputs_dir).ok()?;
    let target_canon = std::fs::canonicalize(p).ok()?;
    target_canon
        .strip_prefix(&root_canon)
        .ok()
        .map(|rel| rel.to_string_lossy().replace('\\', "/"))
}

fn sanitize_job_result(outputs_dir: &Path, kind: &str, mut raw: Value) -> Value {
    if let Some(obj) = raw.as_object_mut() {
        obj.remove("images");
        obj.remove("image");
        if kind == "generate" {
            let rel_paths: Vec<String> = obj
                .get("paths")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|p| p.as_str())
                        .filter_map(|p| to_rel_path(outputs_dir, p))
                        .collect()
                })
                .unwrap_or_default();
            obj.insert("rel_paths".to_string(), json!(rel_paths));
        } else if kind == "upscale" {
            if let Some(path_str) = obj.get("path").and_then(|v| v.as_str()).map(|s| s.to_string()) {
                if let Some(rel) = to_rel_path(outputs_dir, &path_str) {
                    obj.insert("rel_path".to_string(), Value::String(rel));
                }
            }
        }
    }
    raw
}

fn load_history(history_path: &Path) -> HashMap<String, JobRecord> {
    let mut map = HashMap::new();
    let Ok(file) = std::fs::File::open(history_path) else {
        return map;
    };
    let reader = std::io::BufReader::new(file);
    let mut loaded: Vec<JobRecord> = Vec::new();
    for line in reader.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<JobRecord>(trimmed) {
            loaded.push(rec);
        }
    }
    let start = loaded.len().saturating_sub(MAX_HISTORY_LOAD);
    for rec in loaded.into_iter().skip(start) {
        map.insert(rec.id.clone(), rec);
    }
    map
}

fn append_history(history_path: &Path, rec: &JobRecord) {
    if let Some(parent) = history_path.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            warn!("Failed creating job history dir: {e}");
            return;
        }
    }
    let Ok(line) = serde_json::to_string(rec) else {
        return;
    };
    use std::io::Write;
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(history_path)
    {
        let _ = writeln!(file, "{line}");
    }
}

impl JobManager {
    pub fn new(proxy: ProxyState, outputs_dir: PathBuf) -> Self {
        let history_path = outputs_dir.join(".cache").join("jobs_history.jsonl");
        let jobs = load_history(&history_path);
        let (events, _) = broadcast::channel(256);
        Self {
            store: Arc::new(RwLock::new(JobStore {
                jobs,
                payloads: HashMap::new(),
                queue: VecDeque::new(),
                running_id: None,
                cancel_requested: false,
            })),
            notify: Arc::new(Notify::new()),
            events,
            proxy,
            outputs_dir,
            history_path,
        }
    }

    pub fn start_worker(&self) {
        let mgr = self.clone();
        tokio::spawn(async move {
            loop {
                let next_item = {
                    let mut store = mgr.store.write().await;
                    let mut picked: Option<(String, String, Value)> = None;
                    while let Some(id) = store.queue.pop_front() {
                        let is_queued = store
                            .jobs
                            .get(&id)
                            .map(|j| j.status == "queued")
                            .unwrap_or(false);
                        if !is_queued {
                            store.payloads.remove(&id);
                            continue;
                        }
                        let payload = store.payloads.remove(&id).unwrap_or_else(|| json!({}));
                        let kind = store
                            .jobs
                            .get(&id)
                            .map(|j| j.kind.clone())
                            .unwrap_or_else(|| "generate".to_string());
                        if let Some(job) = store.jobs.get_mut(&id) {
                            job.status = "running".to_string();
                            job.started_at = Some(chrono::Utc::now().timestamp_millis());
                            let snapshot = job.clone();
                            store.running_id = Some(id.clone());
                            store.cancel_requested = false;
                            let _ = mgr.events.send(JobEvent {
                                event_type: "job_started".to_string(),
                                job: snapshot,
                            });
                        }
                        picked = Some((id, kind, payload));
                        break;
                    }
                    picked
                };

                let Some((job_id, kind, payload)) = next_item else {
                    mgr.notify.notified().await;
                    continue;
                };

                let endpoint = if kind == "upscale" {
                    "/api/v1/upscale"
                } else {
                    "/api/v1/generate"
                };
                let url = format!("{}{}", mgr.proxy.python_base_url, endpoint);

                let exec_res = mgr.proxy.client.post(&url).json(&payload).send().await;

                let (final_status, final_result, final_error) = match exec_res {
                    Ok(resp) => {
                        let status = resp.status();
                        let text = resp.text().await.unwrap_or_default();
                        let cancel_flag = mgr.store.read().await.cancel_requested;
                        if status.as_u16() == 499 || cancel_flag {
                            ("cancelled", None, Some("Job cancelled".to_string()))
                        } else if !status.is_success() {
                            let detail = serde_json::from_str::<Value>(&text)
                                .ok()
                                .and_then(|v| {
                                    v.get("detail")
                                        .or_else(|| v.get("error"))
                                        .and_then(|d| d.as_str())
                                        .map(|s| s.to_string())
                                })
                                .unwrap_or(text);
                            ("error", None, Some(format!("HTTP {status}: {detail}")))
                        } else {
                            let parsed = serde_json::from_str::<Value>(&text)
                                .unwrap_or_else(|_| json!({ "raw": text }));
                            let clean = sanitize_job_result(&mgr.outputs_dir, &kind, parsed);
                            ("done", Some(clean), None)
                        }
                    }
                    Err(e) => {
                        let cancel_flag = mgr.store.read().await.cancel_requested;
                        if cancel_flag {
                            ("cancelled", None, Some("Job cancelled".to_string()))
                        } else {
                            ("error", None, Some(format!("Python XPU worker unreachable: {e}")))
                        }
                    }
                };

                let finished_rec = {
                    let mut store = mgr.store.write().await;
                    store.running_id = None;
                    store.cancel_requested = false;
                    if let Some(job) = store.jobs.get_mut(&job_id) {
                        job.status = final_status.to_string();
                        job.finished_at = Some(chrono::Utc::now().timestamp_millis());
                        job.result = final_result;
                        job.error = final_error;
                        Some(job.clone())
                    } else {
                        None
                    }
                };

                if let Some(rec) = finished_rec {
                    let hist_path = mgr.history_path.clone();
                    let rec_for_disk = rec.clone();
                    let _ = tokio::task::spawn_blocking(move || append_history(&hist_path, &rec_for_disk)).await;
                    let ev_type = match rec.status.as_str() {
                        "done" => "job_done",
                        "cancelled" => "job_cancelled",
                        _ => "job_error",
                    };
                    let _ = mgr.events.send(JobEvent {
                        event_type: ev_type.to_string(),
                        job: rec,
                    });
                }
            }
        });
    }

    pub async fn enqueue(
        &self,
        kind: &str,
        source: &str,
        payload: Value,
    ) -> Result<JobRecord, String> {
        let kind_clean = match kind.trim().to_ascii_lowercase().as_str() {
            "generate" | "" => "generate",
            "upscale" => "upscale",
            other => return Err(format!("Unsupported job kind '{other}' (expected 'generate' or 'upscale')")),
        };
        if !payload.is_object() {
            return Err("Job payload must be a JSON object".to_string());
        }
        let source_clean = match source.trim().to_ascii_lowercase().as_str() {
            "mcp" => "mcp",
            "ui" => "ui",
            _ => "api",
        };
        let prompt_preview = if kind_clean == "upscale" {
            payload
                .get("model")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|m| format!("Upscale ({m})"))
                .unwrap_or_else(|| "Upscale image".to_string())
        } else {
            let p = payload.get("prompt").and_then(|v| v.as_str()).unwrap_or("").trim();
            if p.chars().count() > 80 {
                format!("{}…", p.chars().take(80).collect::<String>())
            } else if p.is_empty() {
                "Generate image".to_string()
            } else {
                p.to_string()
            }
        };

        let seq = NEXT_JOB_SEQ.fetch_add(1, Ordering::Relaxed);
        let ts = chrono::Utc::now().timestamp_millis();
        let id = format!("job-{ts}-{seq}");
        let rec = JobRecord {
            id: id.clone(),
            kind: kind_clean.to_string(),
            source: source_clean.to_string(),
            status: "queued".to_string(),
            prompt_preview,
            created_at: ts,
            started_at: None,
            finished_at: None,
            result: None,
            error: None,
        };

        {
            let mut store = self.store.write().await;
            store.jobs.insert(id.clone(), rec.clone());
            store.payloads.insert(id.clone(), payload);
            store.queue.push_back(id);
        }

        let _ = self.events.send(JobEvent {
            event_type: "job_queued".to_string(),
            job: rec.clone(),
        });
        self.notify.notify_one();
        Ok(rec)
    }

    pub async fn get_job(&self, id: &str) -> Option<JobRecord> {
        self.store.read().await.jobs.get(id).cloned()
    }

    pub async fn list_jobs(&self, limit: usize) -> Vec<JobRecord> {
        let safe_limit = limit.clamp(1, 200);
        let mut items: Vec<JobRecord> = self.store.read().await.jobs.values().cloned().collect();
        let rank = |s: &str| match s {
            "running" => 0u8,
            "queued" => 1,
            _ => 2,
        };
        items.sort_by(|a, b| {
            rank(&a.status)
                .cmp(&rank(&b.status))
                .then_with(|| b.created_at.cmp(&a.created_at))
        });
        items.truncate(safe_limit);
        items
    }

    pub async fn cancel_job(&self, id: &str) -> Result<JobRecord, (StatusCode, String)> {
        let (rec, hit_running) = {
            let mut store = self.store.write().await;
            let Some(job) = store.jobs.get_mut(id) else {
                return Err((StatusCode::NOT_FOUND, format!("Job not found: {id}")));
            };
            if is_terminal_status(&job.status) {
                return Ok(job.clone());
            }
            if job.status == "queued" {
                job.status = "cancelled".to_string();
                job.finished_at = Some(chrono::Utc::now().timestamp_millis());
                job.error = Some("Cancelled while queued".to_string());
                let rec = job.clone();
                store.payloads.remove(id);
                (rec, false)
            } else {
                let rec = job.clone();
                store.cancel_requested = true;
                (rec, true)
            }
        };

        if hit_running {
            let url = format!("{}/api/v1/interrupt", self.proxy.python_base_url);
            let _ = self.proxy.client.post(&url).json(&json!({})).send().await;
        } else {
            let hist_path = self.history_path.clone();
            let rec_disk = rec.clone();
            let _ = tokio::task::spawn_blocking(move || append_history(&hist_path, &rec_disk)).await;
            let _ = self.events.send(JobEvent {
                event_type: "job_cancelled".to_string(),
                job: rec.clone(),
            });
        }
        Ok(rec)
    }

    pub async fn clear_completed(&self) -> usize {
        let mut store = self.store.write().await;
        let before = store.jobs.len();
        store.jobs.retain(|_, j| !is_terminal_status(&j.status));
        before.saturating_sub(store.jobs.len())
    }

    pub async fn wait_for_job(&self, id: &str, timeout: Duration) -> Option<JobRecord> {
        let mut rx = self.events.subscribe();
        if let Some(current) = self.get_job(id).await {
            if is_terminal_status(&current.status) {
                return Some(current);
            }
        } else {
            return None;
        }

        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            match tokio::time::timeout_at(deadline, rx.recv()).await {
                Ok(Ok(ev)) => {
                    if ev.job.id == id && is_terminal_status(&ev.job.status) {
                        return Some(ev.job);
                    }
                }
                Ok(Err(broadcast::error::RecvError::Lagged(_))) => {
                    if let Some(current) = self.get_job(id).await {
                        if is_terminal_status(&current.status) {
                            return Some(current);
                        }
                    }
                }
                Ok(Err(broadcast::error::RecvError::Closed)) | Err(_) => {
                    return self.get_job(id).await;
                }
            }
        }
    }

    pub async fn run_and_wait(
        &self,
        kind: &str,
        source: &str,
        payload: Value,
    ) -> Result<JobRecord, String> {
        let job = self.enqueue(kind, source, payload).await?;
        let final_rec = self
            .wait_for_job(&job.id, Duration::from_secs(3600))
            .await
            .ok_or_else(|| "Job disappeared while waiting".to_string())?;
        match final_rec.status.as_str() {
            "done" => Ok(final_rec),
            "cancelled" => Err(final_rec
                .error
                .unwrap_or_else(|| "Job cancelled".to_string())),
            _ => Err(final_rec
                .error
                .unwrap_or_else(|| "Job failed".to_string())),
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<JobEvent> {
        self.events.subscribe()
    }
}

pub async fn enqueue_job_handler(
    State(mgr): State<JobManager>,
    Json(req): Json<EnqueueJobRequest>,
) -> Response {
    let kind = req.kind.as_deref().unwrap_or("generate");
    let source = req.source.as_deref().unwrap_or("ui");
    match mgr.enqueue(kind, source, req.payload).await {
        Ok(job) => (StatusCode::ACCEPTED, Json(job)).into_response(),
        Err(msg) => (StatusCode::BAD_REQUEST, Json(json!({ "error": msg }))).into_response(),
    }
}

pub async fn list_jobs_handler(
    State(mgr): State<JobManager>,
    Query(q): Query<ListJobsQuery>,
) -> Response {
    let jobs = mgr.list_jobs(q.limit.unwrap_or(50)).await;
    let queued = jobs.iter().filter(|j| j.status == "queued").count();
    let running = jobs.iter().filter(|j| j.status == "running").count();
    Json(json!({ "jobs": jobs, "queued": queued, "running": running })).into_response()
}

pub async fn get_job_handler(
    State(mgr): State<JobManager>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match mgr.get_job(&id).await {
        Some(job) => Json(job).into_response(),
        None => (StatusCode::NOT_FOUND, Json(json!({ "error": "Job not found" }))).into_response(),
    }
}

pub async fn cancel_job_handler(
    State(mgr): State<JobManager>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match mgr.cancel_job(&id).await {
        Ok(job) => Json(job).into_response(),
        Err((code, msg)) => (code, Json(json!({ "error": msg }))).into_response(),
    }
}

pub async fn clear_completed_handler(State(mgr): State<JobManager>) -> Response {
    let removed = mgr.clear_completed().await;
    Json(json!({ "cleared": removed })).into_response()
}

pub async fn job_events_sse_handler(
    State(mgr): State<JobManager>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = mgr.subscribe();
    let initial_jobs = mgr.list_jobs(50).await;
    let init_payload = json!({ "jobs": initial_jobs });
    let init_event = Event::default()
        .event("snapshot")
        .data(init_payload.to_string());

    let live_stream = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
                    let sse_ev = Event::default().event(ev.event_type).data(data);
                    return Some((Ok::<Event, Infallible>(sse_ev), rx));
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    });

    let combined = stream::iter([Ok::<Event, Infallible>(init_event)]).chain(live_stream);
    Sse::new(combined).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Router};

    #[tokio::test]
    async fn fifo_queue_executes_strips_b64_cancels_and_persists_history() {
        let tmp = std::env::temp_dir().join(format!("arc_forge_jobs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let saved_file = tmp.join("2026-12-13").join("out.png");
        let saved_str = saved_file.to_string_lossy().to_string();

        let mock_app = Router::new()
            .route(
                "/api/v1/generate",
                post(move |Json(body): Json<Value>| {
                    let p = saved_str.clone();
                    async move {
                        tokio::time::sleep(Duration::from_millis(60)).await;
                        Json(json!({
                            "images": ["HUGE_RAW_B64_DATA"],
                            "paths": [p],
                            "seed": 777,
                            "prompt": body["prompt"]
                        }))
                    }
                }),
            )
            .route("/api/v1/interrupt", post(|| async { Json(json!({"ok": true})) }));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let proxy = ProxyState {
            client: reqwest::Client::new(),
            python_base_url: format!("http://{addr}"),
        };
        let mgr = JobManager::new(proxy.clone(), tmp.clone());
        mgr.start_worker();

        let j1 = mgr
            .enqueue("generate", "mcp", json!({ "prompt": "first job" }))
            .await
            .unwrap();
        let j2 = mgr
            .enqueue("generate", "ui", json!({ "prompt": "second job to cancel" }))
            .await
            .unwrap();
        let j3 = mgr
            .enqueue("generate", "api", json!({ "prompt": "third job" }))
            .await
            .unwrap();

        // Cancel j2 while j1 is still running / j2 is queued
        let cancelled = mgr.cancel_job(&j2.id).await.unwrap();
        assert_eq!(cancelled.status, "cancelled");

        let done1 = mgr.wait_for_job(&j1.id, Duration::from_secs(5)).await.unwrap();
        assert_eq!(done1.status, "done");
        let res1 = done1.result.as_ref().unwrap();
        assert!(res1.get("images").is_none());
        assert_eq!(res1["rel_paths"][0], "2026-12-13/out.png");

        let done3 = mgr.wait_for_job(&j3.id, Duration::from_secs(5)).await.unwrap();
        assert_eq!(done3.status, "done");

        // History file persisted and reloads into a fresh JobManager
        let mgr_reloaded = JobManager::new(proxy, tmp.clone());
        assert!(mgr_reloaded.get_job(&j1.id).await.is_some());
        assert!(mgr_reloaded.get_job(&j3.id).await.is_some());

        srv.abort();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
