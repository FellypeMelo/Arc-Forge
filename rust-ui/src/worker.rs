use axum::{extract::State, http::StatusCode, response::IntoResponse, Json};
use serde::Serialize;
use std::{
    path::PathBuf,
    process::Stdio,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{process::Child, sync::Mutex};
use tracing::{error, info, warn};

#[derive(Debug, Clone, Serialize)]
pub struct WorkerStatus {
    pub enabled: bool,
    pub healthy: bool,
    pub state: String,
    pub restarts: u32,
    pub python_url: String,
}

struct Inner {
    child: Option<Child>,
    restarts: u32,
    state: String,
    healthy: bool,
}

pub struct WorkerSupervisor {
    python_bin: String,
    server_script: PathBuf,
    python_host: String,
    python_port: u16,
    models_dir: PathBuf,
    outputs_dir: PathBuf,
    enabled: bool,
    silence_stdout: AtomicBool,
    client: reqwest::Client,
    inner: Mutex<Inner>,
}

impl WorkerSupervisor {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        python_bin: String,
        server_script: PathBuf,
        python_host: String,
        python_port: u16,
        models_dir: PathBuf,
        outputs_dir: PathBuf,
        enabled: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            python_bin,
            server_script,
            python_host,
            python_port,
            models_dir,
            outputs_dir,
            enabled,
            silence_stdout: AtomicBool::new(false),
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(2))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new()),
            inner: Mutex::new(Inner {
                child: None,
                restarts: 0,
                state: if enabled { "starting".into() } else { "external".into() },
                healthy: false,
            }),
        })
    }

    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.python_host, self.python_port)
    }

    pub fn silence_child_stdout(&self) {
        self.silence_stdout.store(true, Ordering::Relaxed);
    }

    pub async fn probe_healthy(&self) -> bool {
        let url = format!("{}/api/v1/health", self.base_url());
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(300))
            .build()
            .unwrap_or_else(|_| self.client.clone());
        client
            .get(&url)
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
    }

    async fn spawn_locked(&self, inner: &mut Inner) {
        if !self.enabled {
            return;
        }
        let child_stdout = if self.silence_stdout.load(Ordering::Relaxed) {
            Stdio::null()
        } else {
            Stdio::inherit()
        };
        let mut cmd = tokio::process::Command::new(&self.python_bin);
        cmd.arg(&self.server_script)
            .arg("--host")
            .arg(&self.python_host)
            .arg("--port")
            .arg(self.python_port.to_string())
            .arg("--models-dir")
            .arg(&self.models_dir)
            .arg("--outputs-dir")
            .arg(&self.outputs_dir)
            .stdout(child_stdout)
            .stderr(Stdio::inherit())
            .kill_on_drop(true);

        match cmd.spawn() {
            Ok(child) => {
                info!("Spawned Python XPU worker (port {})", self.python_port);
                inner.child = Some(child);
                inner.state = "starting".into();
            }
            Err(e) => {
                error!("Failed to spawn Python XPU worker: {e}");
                inner.state = format!("spawn_error: {e}");
            }
        }
    }

    pub async fn start_monitor(self: Arc<Self>) {
        if self.enabled {
            let mut guard = self.inner.lock().await;
            self.spawn_locked(&mut guard).await;
        }

        let health_url = format!("{}/api/v1/health", self.base_url());
        tokio::spawn(async move {
            let mut backoff_secs = 2u64;
            loop {
                tokio::time::sleep(Duration::from_secs(2)).await;

                let ok = self
                    .client
                    .get(&health_url)
                    .send()
                    .await
                    .map(|r| r.status().is_success())
                    .unwrap_or(false);

                let mut guard = self.inner.lock().await;
                guard.healthy = ok;
                if ok {
                    guard.state = "running".into();
                    backoff_secs = 2;
                    continue;
                }

                if !self.enabled {
                    guard.state = "unreachable".into();
                    continue;
                }

                let exited = match guard.child.as_mut() {
                    Some(c) => matches!(c.try_wait(), Ok(Some(_)) | Err(_)),
                    None => true,
                };

                if exited {
                    guard.restarts += 1;
                    warn!(
                        "Python XPU worker exited unexpectedly; restarting in {}s (restart #{})",
                        backoff_secs, guard.restarts
                    );
                    guard.state = "restarting".into();
                    drop(guard);
                    tokio::time::sleep(Duration::from_secs(backoff_secs)).await;
                    backoff_secs = (backoff_secs * 2).min(16);
                    let mut guard = self.inner.lock().await;
                    self.spawn_locked(&mut guard).await;
                }
            }
        });
    }

    pub async fn status(&self) -> WorkerStatus {
        let guard = self.inner.lock().await;
        WorkerStatus {
            enabled: self.enabled,
            healthy: guard.healthy,
            state: guard.state.clone(),
            restarts: guard.restarts,
            python_url: self.base_url(),
        }
    }

    pub async fn restart(&self) -> WorkerStatus {
        let mut guard = self.inner.lock().await;
        if let Some(mut child) = guard.child.take() {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        guard.healthy = false;
        guard.restarts += 1;
        if self.enabled {
            self.spawn_locked(&mut guard).await;
        }
        WorkerStatus {
            enabled: self.enabled,
            healthy: guard.healthy,
            state: guard.state.clone(),
            restarts: guard.restarts,
            python_url: self.base_url(),
        }
    }
}

pub async fn worker_status_handler(State(sup): State<Arc<WorkerSupervisor>>) -> Json<WorkerStatus> {
    Json(sup.status().await)
}

pub async fn worker_restart_handler(State(sup): State<Arc<WorkerSupervisor>>) -> impl IntoResponse {
    let st = sup.restart().await;
    (StatusCode::OK, Json(st))
}
