use axum::{
    http::{header, StatusCode},
    response::{Html, IntoResponse, Response},
};

pub const INDEX_HTML: &str = include_str!("../web/index.html");
pub const STYLE_CSS: &str = include_str!("../web/style.css");
pub const APP_JS: &str = include_str!("../web/app.js");
pub const LOGO_SVG: &str = include_str!("../web/logo.svg");

pub async fn serve_index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

pub async fn serve_css() -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        STYLE_CSS,
    )
        .into_response()
}

pub async fn serve_js() -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/javascript; charset=utf-8")],
        APP_JS,
    )
        .into_response()
}

pub async fn serve_logo() -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "image/svg+xml; charset=utf-8")],
        LOGO_SVG,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request, routing::get, Router};
    use tower::ServiceExt;

    #[tokio::test]
    async fn embedded_assets_serve_with_200_and_expected_content() {
        let app = Router::new()
            .route("/", get(serve_index))
            .route("/style.css", get(serve_css))
            .route("/app.js", get(serve_js))
            .route("/logo.svg", get(serve_logo));

        let r_html = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(r_html.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(r_html.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&bytes).contains("Arc-Forge"));

        let r_css = app
            .clone()
            .oneshot(Request::builder().uri("/style.css").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(r_css.status(), StatusCode::OK);

        let r_js = app
            .clone()
            .oneshot(Request::builder().uri("/app.js").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(r_js.status(), StatusCode::OK);

        let r_logo = app
            .oneshot(Request::builder().uri("/logo.svg").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(r_logo.status(), StatusCode::OK);
        let logo_bytes = axum::body::to_bytes(r_logo.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(String::from_utf8_lossy(&logo_bytes).contains("<svg"));
    }
}
