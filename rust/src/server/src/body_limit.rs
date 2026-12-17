// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use anyhow::{Context as _, Result, ensure};

const ENV: &str = "VLLM_HTTP_MAX_REQUEST_BODY_BYTES";

/// HTTP JSON and gRPC input limit, independent of decoded media and token limits.
pub(crate) fn request_body_limit() -> Result<usize> {
    let value = std::env::var(ENV).ok();
    parse_limit(value.as_deref())
}

fn parse_limit(value: Option<&str>) -> Result<usize> {
    let Some(value) = value else {
        return Ok(crate::DEFAULT_REQUEST_BODY_LIMIT_BYTES);
    };
    let bytes = value
        .parse::<usize>()
        .with_context(|| format!("{ENV} must be a positive integer in bytes"))?;
    ensure!(bytes > 0, "{ENV} must be a positive integer in bytes");
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        body::Body,
        extract::DefaultBodyLimit,
        http::{Request, StatusCode},
        routing::post,
    };
    use tower::ServiceExt as _;

    #[test]
    fn body_limit_configuration() {
        assert_eq!(parse_limit(None).unwrap(), 32 * 1024 * 1024);
        assert_eq!(parse_limit(Some("268435456")).unwrap(), 256 * 1024 * 1024);
        for value in ["", "0", "-1", "256MiB", "9999999999999999999999999999"] {
            assert!(parse_limit(Some(value)).is_err(), "{value}");
        }
    }

    #[tokio::test]
    async fn configured_limit_accepts_document_above_default_but_remains_bounded() {
        let app = |limit| {
            Router::new()
                .route("/", post(|_: String| async { StatusCode::OK }))
                .layer(DefaultBodyLimit::max(limit))
        };
        let request = || Request::post("/").body(Body::from("x".repeat(33 * 1024 * 1024))).unwrap();
        assert_eq!(
            app(parse_limit(None).unwrap()).oneshot(request()).await.unwrap().status(),
            StatusCode::PAYLOAD_TOO_LARGE
        );
        assert_eq!(
            app(parse_limit(Some("67108864")).unwrap())
                .oneshot(request())
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
    }
}
