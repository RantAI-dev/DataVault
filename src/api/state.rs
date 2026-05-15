//! HTTP application state and auth config.
//!
//! `AppState` is the minimal shared handle the axum router needs. Auth is
//! optional bearer-token validation; the KB plumbing itself is built lazily
//! inside the router on first request (config + sqlite store + embedder +
//! optional reranker) so `--help` and startup remain cheap.

use std::sync::Arc;

use axum::http::HeaderMap;

/// Minimal HTTP application state.
///
/// The KB context (sqlite store, embedder, reranker) is constructed lazily
/// inside the router from env vars on first request, so `AppState` only
/// needs to carry auth configuration today.
#[derive(Clone)]
pub struct AppState {
    pub auth: Arc<AuthConfig>,
}

/// Bearer-token auth configuration.
///
/// `require_bearer = false` is the default; useful for local development.
/// Production deployments should set `require_bearer = true` and supply at
/// least one token via `--tokens` or `DATAVAULT_AUTH_TOKENS`.
#[derive(Debug, Clone, Default)]
pub struct AuthConfig {
    pub require_bearer: bool,
    pub valid_tokens: Vec<String>,
}

impl AppState {
    pub fn new(auth: AuthConfig) -> Self {
        Self {
            auth: Arc::new(auth),
        }
    }
}

/// Reason the request failed bearer-auth. Kept narrow on purpose: the
/// HTTP boundary maps both variants to the same 401 response, but the
/// distinction keeps logs useful and avoids `Result<(), ()>` (clippy lint).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthError {
    /// `Authorization` header missing or not parseable as `Bearer <token>`.
    Missing,
    /// Token present but not in the configured allow-list.
    InvalidToken,
}

/// Validate the `Authorization: Bearer <token>` header against the
/// configured auth policy.
///
/// Returns `Ok(())` when:
/// - `require_bearer` is `false`, OR
/// - the bearer prefix is present and the token is in the valid list.
pub fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), AuthError> {
    if !state.auth.require_bearer {
        return Ok(());
    }
    let token = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| {
            s.strip_prefix("Bearer ")
                .or_else(|| s.strip_prefix("bearer "))
        });
    match token {
        Some(t) if state.auth.valid_tokens.iter().any(|v| v == t) => Ok(()),
        Some(_) => Err(AuthError::InvalidToken),
        None => Err(AuthError::Missing),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{HeaderMap, HeaderValue};

    #[test]
    fn check_auth_skipped_when_not_required() {
        let state = AppState::new(AuthConfig {
            require_bearer: false,
            valid_tokens: vec![],
        });
        let headers = HeaderMap::new();
        assert!(check_auth(&state, &headers).is_ok());
    }

    #[test]
    fn check_auth_accepts_valid_token() {
        let state = AppState::new(AuthConfig {
            require_bearer: true,
            valid_tokens: vec!["good".into()],
        });
        let mut headers = HeaderMap::new();
        headers.insert("authorization", HeaderValue::from_static("Bearer good"));
        assert!(check_auth(&state, &headers).is_ok());
    }

    #[test]
    fn check_auth_rejects_invalid_token() {
        let state = AppState::new(AuthConfig {
            require_bearer: true,
            valid_tokens: vec!["good".into()],
        });
        let mut headers = HeaderMap::new();
        headers.insert("authorization", HeaderValue::from_static("Bearer bad"));
        assert!(check_auth(&state, &headers).is_err());
    }

    #[test]
    fn check_auth_rejects_missing_header() {
        let state = AppState::new(AuthConfig {
            require_bearer: true,
            valid_tokens: vec!["good".into()],
        });
        let headers = HeaderMap::new();
        assert!(check_auth(&state, &headers).is_err());
    }
}
