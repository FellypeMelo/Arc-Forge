use axum::{
    body::Body,
    extract::{Request, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
};
use futures::TryStreamExt;
use std::io;

#[derive(Clone)]
pub struct ProxyState {
    pub client: reqwest::Client,
    pub python_base_url: String,
}

pub async fn proxy_handler(State(state): State<ProxyState>, req: Request) -> Response {
    let method = req.method().clone();
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/");
    let target_url = format!("{}{}", state.python_base_url, path_and_query);

    let is_sse = path_and_query.starts_with("/api/v1/events");

    let req_headers = req.headers().clone();
    let body_bytes = match axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => return (StatusCode::BAD_REQUEST, format!("Invalid request body: {e}")).into_response(),
    };

    let req_method = reqwest::Method::from_bytes(method.as_str().as_bytes())
        .unwrap_or(reqwest::Method::GET);
    let mut builder = state.client.request(req_method, &target_url);

    if let Some(ct) = req_headers.get(header::CONTENT_TYPE) {
        if let Ok(val) = ct.to_str() {
            builder = builder.header(header::CONTENT_TYPE, val);
        }
    }
    if !body_bytes.is_empty() {
        builder = builder.body(body_bytes);
    }

    let upstream = match builder.send().await {
        Ok(resp) => resp,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                format!("Python XPU worker unavailable: {e}"),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::OK);
    let content_type = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or(if is_sse { "text/event-stream" } else { "application/json" })
        .to_string();

    if is_sse {
        let stream = upstream
            .bytes_stream()
            .map_err(|e| io::Error::other(e.to_string()));
        return Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .header("x-accel-buffering", "no")
            .header(header::CONNECTION, "keep-alive")
            .body(Body::from_stream(stream))
            .unwrap_or_else(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Stream error").into_response());
    }

    match upstream.bytes().await {
        Ok(bytes) => (
            status,
            [(header::CONTENT_TYPE, content_type)],
            Body::from(bytes),
        )
            .into_response(),
        Err(e) => (StatusCode::BAD_GATEWAY, format!("Upstream read error: {e}")).into_response(),
    }
}
