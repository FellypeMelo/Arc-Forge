mod assets;
mod civitai;
mod gallery;
mod hf;
mod jobs;
mod mcp;
mod presets;
mod proxy;
mod secrets;
mod worker;

use axum::{
    extract::{Request, State},
    http::{
        header::{self, HeaderName},
        Method, StatusCode,
    },
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{any, delete, get, post},
    Json, Router,
};
use clap::Parser;
use gallery::GalleryState;
use hf::HfState;
use jobs::JobManager;
use mcp::McpState;
use presets::PresetState;
use proxy::ProxyState;
use secrets::{default_env_path, get_secrets_handler, save_secrets_handler, SecretStore};
use std::{net::SocketAddr, path::{Path, PathBuf}, sync::Arc, time::Duration};
use tower_http::cors::CorsLayer;
use tracing::info;
use worker::WorkerSupervisor;

#[derive(Parser, Debug)]
#[command(name = "arc-forge-ui", version, about = "Arc-Forge Rust Web Gateway")]
struct Cli {
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 7860)]
    port: u16,
    #[arg(long, default_value = "127.0.0.1")]
    python_host: String,
    #[arg(long, default_value_t = 7861)]
    python_port: u16,
    #[arg(long, default_value = "python3")]
    python_bin: String,
    #[arg(long, default_value = "server.py")]
    server_script: PathBuf,
    #[arg(long, default_value = "models")]
    models_dir: PathBuf,
    #[arg(long, default_value = "outputs")]
    outputs_dir: PathBuf,
    #[arg(long, default_value_t = false)]
    no_spawn: bool,
    #[arg(long, default_value_t = false)]
    mcp_stdio: bool,
    #[arg(long)]
    mcp_gateway_url: Option<String>,
    #[arg(long)]
    api_token: Option<String>,
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let min_len = a.len().min(b.len());
    for i in 0..min_len {
        diff |= (a[i] ^ b[i]) as usize;
    }
    diff == 0
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(s) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(s, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn extract_bearer_or_key(req: &Request) -> Option<String> {
    if let Some(auth) = req.headers().get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let trimmed = auth.trim();
        if let Some(rest) = trimmed.strip_prefix("Bearer ").or_else(|| trimmed.strip_prefix("bearer ")) {
            let tok = rest.trim();
            if !tok.is_empty() {
                return Some(tok.to_string());
            }
        }
    }
    if let Some(key) = req.headers().get("x-api-key").and_then(|v| v.to_str().ok()) {
        let tok = key.trim();
        if !tok.is_empty() {
            return Some(tok.to_string());
        }
    }
    if let Some(query) = req.uri().query() {
        for pair in query.split('&') {
            if let Some(val) = pair.strip_prefix("token=") {
                let decoded = percent_decode(val);
                let tok = decoded.trim();
                if !tok.is_empty() {
                    return Some(tok.to_string());
                }
            }
        }
    }
    None
}

async fn api_token_middleware(
    State(expected): State<Option<Arc<String>>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(expected_tok) = expected else {
        return next.run(req).await;
    };
    if req.method() == Method::OPTIONS {
        return next.run(req).await;
    }
    let path = req.uri().path();
    let protected = path.starts_with("/api/")
        || path.starts_with("/v1/")
        || path.starts_with("/gallery/api/")
        || path == "/mcp";
    if !protected {
        return next.run(req).await;
    }
    let provided = extract_bearer_or_key(&req);
    let authorized = provided
        .as_deref()
        .map(|cand| constant_time_eq(cand.as_bytes(), expected_tok.as_bytes()))
        .unwrap_or(false);
    if !authorized {
        return (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({ "error": "Unauthorized: missing or invalid API token" })),
        )
            .into_response();
    }
    next.run(req).await
}

#[allow(clippy::too_many_arguments)]
fn build_router(
    gallery_state: GalleryState,
    proxy_state: ProxyState,
    civitai_state: civitai::CivitaiState,
    hf_state: HfState,
    job_manager: JobManager,
    preset_state: PresetState,
    supervisor: Arc<WorkerSupervisor>,
    secret_store: SecretStore,
    api_token: Option<String>,
) -> Router {
    let mcp_state = McpState {
        proxy: proxy_state.clone(),
        gallery: gallery_state.clone(),
        civitai: civitai_state.clone(),
        hf: hf_state.clone(),
        jobs: job_manager.clone(),
        presets: preset_state.clone(),
        supervisor: supervisor.clone(),
    };

    let worker_routes = Router::new()
        .route("/api/v1/worker/status", get(worker::worker_status_handler))
        .route("/api/v1/worker/restart", post(worker::worker_restart_handler))
        .with_state(supervisor);

    let civitai_routes = Router::new()
        .route("/api/v1/civitai/models", get(civitai::list_civitai_models))
        .route("/api/v1/civitai/models/{id}", get(civitai::get_civitai_model))
        .route("/api/v1/civitai/download", post(civitai::start_civitai_download))
        .route("/api/v1/civitai/downloads", get(civitai::list_civitai_downloads))
        .route(
            "/api/v1/civitai/downloads/{id}/cancel",
            post(civitai::cancel_civitai_download),
        )
        .with_state(civitai_state);

    let hf_routes = Router::new()
        .route("/api/v1/hf/models", get(hf::search_hf_models))
        .route("/api/v1/hf/files", get(hf::list_hf_files))
        .route("/api/v1/hf/download", post(hf::start_hf_download))
        .route("/api/v1/hf/downloads", get(hf::list_hf_downloads))
        .route("/api/v1/hf/downloads/{id}/cancel", post(hf::cancel_hf_download))
        .with_state(hf_state);

    // Register static /events and /completed BEFORE /{id}
    let job_routes = Router::new()
        .route(
            "/api/v1/jobs",
            post(jobs::enqueue_job_handler).get(jobs::list_jobs_handler),
        )
        .route("/api/v1/jobs/events", get(jobs::job_events_sse_handler))
        .route("/api/v1/jobs/completed", delete(jobs::clear_completed_handler))
        .route("/api/v1/jobs/{id}", get(jobs::get_job_handler))
        .route("/api/v1/jobs/{id}/cancel", post(jobs::cancel_job_handler))
        .with_state(job_manager);

    let preset_routes = Router::new()
        .route(
            "/api/v1/presets",
            get(presets::list_presets_handler).post(presets::save_preset_handler),
        )
        .route("/api/v1/presets/{name}", delete(presets::delete_preset_handler))
        .with_state(preset_state);

    let gallery_routes = Router::new()
        .route("/gallery/api/images", get(gallery::list_images))
        .route("/gallery/api/images/{*path}", delete(gallery::delete_image))
        .route("/gallery/thumbs/{*path}", get(gallery::serve_thumbnail))
        .route("/gallery/files/{*path}", get(gallery::serve_image))
        .with_state(gallery_state);

    let proxy_routes = Router::new()
        .route("/api/v1/{*path}", any(proxy::proxy_handler))
        .route("/v1/{*path}", any(proxy::proxy_handler))
        .with_state(proxy_state);

    let mcp_routes = Router::new()
        .route(
            "/mcp",
            post(mcp::mcp_post_handler)
                .get(mcp::mcp_get_handler)
                .delete(mcp::mcp_delete_handler),
        )
        .with_state(mcp_state);

    let settings_routes = Router::new()
        .route(
            "/api/v1/settings/secrets",
            get(get_secrets_handler).post(save_secrets_handler),
        )
        .with_state(secret_store);

    let token_state = api_token
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(Arc::new);

    Router::new()
        .route("/", get(assets::serve_index))
        .route("/style.css", get(assets::serve_css))
        .route("/app.js", get(assets::serve_js))
        .route("/logo.svg", get(assets::serve_logo))
        .merge(worker_routes)
        .merge(civitai_routes)
        .merge(hf_routes)
        .merge(job_routes)
        .merge(preset_routes)
        .merge(gallery_routes)
        .merge(settings_routes)
        .merge(proxy_routes)
        .merge(mcp_routes)
        .layer(middleware::from_fn_with_state(token_state, api_token_middleware))
        .layer(
            CorsLayer::permissive()
                .expose_headers([HeaderName::from_static("mcp-session-id")]),
        )
}

fn resolve_python_bin(raw: &str, models_dir: &Path) -> String {
    if raw != "python3" {
        return raw.to_string();
    }
    let rel_venv = if cfg!(windows) {
        Path::new("venv").join("Scripts").join("python.exe")
    } else {
        Path::new("venv").join("bin").join("python")
    };
    if let Some(root) = models_dir.parent() {
        let candidate = root.join(&rel_venv);
        if candidate.is_file() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    if rel_venv.is_file() {
        return rel_venv.to_string_lossy().into_owned();
    }
    raw.to_string()
}

fn resolve_server_script(raw: &Path, models_dir: &Path) -> PathBuf {
    if raw == Path::new("server.py") && !raw.exists() {
        if let Some(root) = models_dir.parent() {
            let candidate = root.join("server.py");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    raw.to_path_buf()
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let python_bin = resolve_python_bin(&cli.python_bin, &cli.models_dir);
    let server_script = resolve_server_script(&cli.server_script, &cli.models_dir);
    let resolved_token = cli.api_token.clone().or_else(|| {
        std::env::var("ARC_FORGE_API_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    });

    if cli.mcp_stdio {
        tracing_subscriber::fmt().with_writer(std::io::stderr).init();
        if let Some(gateway_url) = cli.mcp_gateway_url {
            return mcp::run_stdio_bridge(&gateway_url, resolved_token.as_deref()).await;
        }
        std::fs::create_dir_all(&cli.outputs_dir)?;
        std::fs::create_dir_all(&cli.models_dir)?;

        let supervisor = WorkerSupervisor::new(
            python_bin.clone(),
            server_script.clone(),
            cli.python_host,
            cli.python_port,
            cli.models_dir.clone(),
            cli.outputs_dir.clone(),
            !cli.no_spawn,
        );
        supervisor.silence_child_stdout();

        let proxy_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(3600))
            .build()?;
        let proxy_state = ProxyState {
            client: proxy_client,
            python_base_url: supervisor.base_url(),
        };
        let job_manager = JobManager::new(proxy_state.clone(), cli.outputs_dir.clone());
        job_manager.start_worker();

        let secret_store = SecretStore::load(default_env_path(&cli.models_dir));
        let mcp_state = McpState {
            proxy: proxy_state,
            gallery: GalleryState::new(cli.outputs_dir.clone()),
            civitai: civitai::CivitaiState::with_secrets(cli.models_dir.clone(), secret_store.clone())?,
            hf: HfState::with_secrets(cli.models_dir, secret_store)?,
            jobs: job_manager,
            presets: PresetState::new(cli.outputs_dir),
            supervisor: supervisor.clone(),
        };

        if !cli.no_spawn && !supervisor.probe_healthy().await {
            supervisor.clone().start_monitor().await;
        }
        return mcp::run_stdio(mcp_state).await;
    }

    tracing_subscriber::fmt().init();

    std::fs::create_dir_all(&cli.outputs_dir)?;
    std::fs::create_dir_all(&cli.models_dir)?;

    let supervisor = WorkerSupervisor::new(
        python_bin,
        server_script,
        cli.python_host,
        cli.python_port,
        cli.models_dir.clone(),
        cli.outputs_dir.clone(),
        !cli.no_spawn,
    );

    let proxy_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3600))
        .build()?;
    let proxy_state = ProxyState {
        client: proxy_client,
        python_base_url: supervisor.base_url(),
    };
    let job_manager = JobManager::new(proxy_state.clone(), cli.outputs_dir.clone());
    job_manager.start_worker();

    let secret_store = SecretStore::load(default_env_path(&cli.models_dir));
    let app = build_router(
        GalleryState::new(cli.outputs_dir.clone()),
        proxy_state,
        civitai::CivitaiState::with_secrets(cli.models_dir.clone(), secret_store.clone())?,
        HfState::with_secrets(cli.models_dir, secret_store.clone())?,
        job_manager,
        PresetState::new(cli.outputs_dir),
        supervisor.clone(),
        secret_store,
        resolved_token,
    );

    supervisor.start_monitor().await;

    let addr: SocketAddr = format!("{}:{}", cli.host, cli.port).parse()?;
    info!("Arc-Forge UI listening on http://{}", addr);
    println!("Arc-Forge Web UI ready at http://{}", addr);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::{Request, StatusCode}};
    use tower::ServiceExt;

    fn make_router(tmp: &PathBuf, api_token: Option<String>) -> Router {
        let sup = WorkerSupervisor::new(
            "python3".into(),
            PathBuf::from("server.py"),
            "127.0.0.1".into(),
            7861,
            tmp.clone(),
            tmp.clone(),
            false,
        );
        let proxy = ProxyState {
            client: reqwest::Client::new(),
            python_base_url: "http://127.0.0.1:7861".into(),
        };
        let jobs = JobManager::new(proxy.clone(), tmp.clone());
        let secrets = SecretStore::load(tmp.join(".env"));
        build_router(
            GalleryState::new(tmp.clone()),
            proxy,
            civitai::CivitaiState::with_secrets(tmp.clone(), secrets.clone()).unwrap(),
            HfState::with_secrets(tmp.clone(), secrets.clone()).unwrap(),
            jobs,
            PresetState::new(tmp.clone()),
            sup,
            secrets,
            api_token,
        )
    }

    #[tokio::test]
    async fn router_serves_ui_and_blocks_missing_gallery_file() {
        let tmp = std::env::temp_dir().join(format!("arc_forge_router_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let app = make_router(&tmp, None);

        let res = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        let res_missing = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/gallery/files/../../etc/passwd")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_ne!(res_missing.status(), StatusCode::OK);

        let mcp_init = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(mcp_init.status(), StatusCode::OK);
        assert!(mcp_init.headers().contains_key("mcp-session-id"));

        let mcp_notif = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(mcp_notif.status(), StatusCode::ACCEPTED);

        let mcp_get = app
            .clone()
            .oneshot(Request::builder().method("GET").uri("/mcp").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(mcp_get.status(), StatusCode::METHOD_NOT_ALLOWED);

        let mcp_del = app
            .oneshot(Request::builder().method("DELETE").uri("/mcp").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(mcp_del.status(), StatusCode::NO_CONTENT);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn api_token_middleware_protects_api_and_mcp_while_serving_ui() {
        let tmp = std::env::temp_dir().join(format!("arc_forge_auth_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let app = make_router(&tmp, Some("secret-token-123".into()));

        // UI root stays accessible
        let ui = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(ui.status(), StatusCode::OK);

        // Unauthenticated API & MCP blocked with 401
        let unauth_presets = app
            .clone()
            .oneshot(Request::builder().uri("/api/v1/presets").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(unauth_presets.status(), StatusCode::UNAUTHORIZED);

        let unauth_mcp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth_mcp.status(), StatusCode::UNAUTHORIZED);

        // Bearer, X-API-Key, and ?token= succeed
        let bearer = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp")
                    .header("authorization", "Bearer secret-token-123")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bearer.status(), StatusCode::OK);

        let xkey = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/v1/presets")
                    .header("x-api-key", "secret-token-123")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(xkey.status(), StatusCode::OK);

        let qtok = app
            .oneshot(
                Request::builder()
                    .uri("/api/v1/presets?token=secret-token-123")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(qtok.status(), StatusCode::OK);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
