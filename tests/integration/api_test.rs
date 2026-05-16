//! HTTP integration tests for the `/api/v1/kb/*` surface.
//!
//! Each test:
//! 1. Stands up a fresh SQLite KB under a `TempDir` and points
//!    `DATAVAULT_DB_PATH` at it via [`ENV_LOCK`] (the lock serializes tests
//!    that mutate process-wide env vars + the shared SQLite file).
//! 2. Builds an [`AppState`] with the appropriate auth config and binds an
//!    axum server on `127.0.0.1:0` so each test owns a unique port.
//! 3. Issues HTTP calls via `reqwest` and asserts on response shape.
//!
//! The handlers that go through the embedding provider (`POST /search`,
//! `POST /documents`, `POST /re-embed`) are not exercised over the live
//! network here — re-embed with `dry_run=true` exercises the SQL path
//! without hitting the embedder when the store has no chunks. Search /
//! ingest against a real embedder live in `cli_test.rs` behind `#[ignore]`.

use std::net::SocketAddr;

use chrono::Utc;
use serde_json::Value;
use tempfile::TempDir;

use super::common::ENV_LOCK;
use datavault::api::{router, AppState, AuthConfig};
use datavault::store::sqlite::SqliteStore;
use datavault::store::MetadataStore;
use datavault::{Document, DocumentId};

// ────────────────────────────────────────────────────────────────────────────
// Harness — boots the KB router on a random port, returns the base URL.
// ────────────────────────────────────────────────────────────────────────────

/// Hold-onto-me-or-I-leak handle. The `_lock_guard` holds the test
/// serializer for the harness's life so other tests wait until the current
/// one's I/O is complete. The server task is leaked intentionally; tokio
/// reaps it at runtime teardown.
struct Harness {
    base_url: String,
    _tmp: TempDir,
    _lock_guard: std::sync::MutexGuard<'static, ()>,
}

/// Stand up the KB router under a fresh per-test sqlite file. `seed_docs`
/// runs after the store is opened so callers can pre-populate documents.
async fn start_harness<F>(seed_docs: F) -> Harness
where
    F: FnOnce(SqliteStore) -> futures::future::BoxFuture<'static, ()>,
{
    start_harness_with_auth(false, &[], seed_docs).await
}

async fn start_harness_with_auth<F>(
    require_bearer: bool,
    tokens: &[String],
    seed_docs: F,
) -> Harness
where
    F: FnOnce(SqliteStore) -> futures::future::BoxFuture<'static, ()>,
{
    let lock_guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let tmp = TempDir::new().expect("tempdir");
    let db = tmp.path().join("kb.db");

    std::env::set_var("DATAVAULT_DB_PATH", &db);
    std::env::set_var("KB_DB_PATH", &db);
    std::env::set_var("KB_EMBEDDING_DIM", "4");
    std::env::set_var("KB_EMBEDDING_API_KEY", "");
    std::env::set_var("OPENROUTER_API_KEY", "");

    // Pre-create the store so the schema matches the env dim before any
    // handler opens its own connection.
    let store = SqliteStore::open(&db, 4).await.expect("open sqlite store");
    seed_docs(store).await;

    let state = AppState::new(AuthConfig {
        require_bearer,
        valid_tokens: tokens.to_vec(),
    });
    let app = router(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind 127.0.0.1:0");
    let addr: SocketAddr = listener.local_addr().expect("local_addr");
    let base_url = format!("http://{addr}");

    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    Harness {
        base_url,
        _tmp: tmp,
        _lock_guard: lock_guard,
    }
}

fn sample_doc(id: &str, title: &str) -> Document {
    Document {
        id: DocumentId(id.into()),
        title: title.into(),
        content: format!("body of {title}"),
        categories: vec!["FAQ".into()],
        subcategory: None,
        metadata: serde_json::json!({}),
        s3_key: None,
        file_type: None,
        mime_type: None,
        file_size: None,
        organization_id: Some("test_org_a".into()),
        created_by: None,
        session_id: None,
        artifact_type: None,
        created_at: Utc::now(),
        updated_at: Utc::now(),
        deleted_at: None,
        retention_days: None,
        retrieval_count: 0,
        last_retrieved_at: None,
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Tests.
// ────────────────────────────────────────────────────────────────────────────

#[tokio::test]
async fn kb_list_empty_returns_empty_array() {
    let h = start_harness(|_store| Box::pin(async move {})).await;

    let resp = reqwest::get(format!("{}/api/v1/kb/documents", h.base_url))
        .await
        .expect("request");
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");
    assert!(body.is_array(), "expected array, got: {body}");
    assert_eq!(body.as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn kb_list_after_seed_returns_documents() {
    let h = start_harness(|store| {
        Box::pin(async move {
            store
                .create_document(&sample_doc("test_doc_a", "Seeded Doc"))
                .await
                .expect("seed");
        })
    })
    .await;

    let resp = reqwest::get(format!("{}/api/v1/kb/documents", h.base_url))
        .await
        .expect("request");
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");
    let arr = body.as_array().expect("array");
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0]["title"], "Seeded Doc");
    assert_eq!(arr[0]["id"], "test_doc_a");
}

#[tokio::test]
async fn kb_get_nonexistent_returns_404() {
    let h = start_harness(|_store| Box::pin(async move {})).await;

    let resp = reqwest::get(format!("{}/api/v1/kb/documents/test_missing", h.base_url))
        .await
        .expect("request");
    assert_eq!(resp.status(), 404);
    let body: Value = resp.json().await.expect("json body");
    assert_eq!(body["error"], "not_found");
    assert!(
        body["detail"]
            .as_str()
            .is_some_and(|s| s.contains("test_missing")),
        "detail should mention id: {body}"
    );
}

#[tokio::test]
async fn kb_get_existing_returns_document() {
    let h = start_harness(|store| {
        Box::pin(async move {
            store
                .create_document(&sample_doc("test_doc_get", "Gettable"))
                .await
                .expect("seed");
        })
    })
    .await;

    let resp = reqwest::get(format!("{}/api/v1/kb/documents/test_doc_get", h.base_url))
        .await
        .expect("request");
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");
    assert_eq!(body["title"], "Gettable");
}

#[tokio::test]
async fn kb_delete_soft_hides_doc_from_list_and_get() {
    let h = start_harness(|store| {
        Box::pin(async move {
            store
                .create_document(&sample_doc("test_doc_del", "Deletable"))
                .await
                .expect("seed");
        })
    })
    .await;

    let client = reqwest::Client::new();

    let del = client
        .delete(format!("{}/api/v1/kb/documents/test_doc_del", h.base_url))
        .send()
        .await
        .expect("delete");
    assert_eq!(del.status(), 200);
    let del_body: Value = del.json().await.expect("delete body");
    assert_eq!(del_body["mode"], "soft");
    assert_eq!(del_body["id"], "test_doc_del");

    let after = reqwest::get(format!("{}/api/v1/kb/documents/test_doc_del", h.base_url))
        .await
        .expect("get after delete");
    assert_eq!(after.status(), 404);

    let listing: Value = reqwest::get(format!("{}/api/v1/kb/documents", h.base_url))
        .await
        .expect("list")
        .json()
        .await
        .expect("list json");
    assert_eq!(listing.as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn kb_drift_returns_report_with_current_model() {
    let h = start_harness(|_store| Box::pin(async move {})).await;

    let resp = reqwest::get(format!("{}/api/v1/kb/drift", h.base_url))
        .await
        .expect("request");
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");
    assert!(body["current_model"].is_string());
    assert_eq!(body["in_sync"], true);
    assert_eq!(body["total_chunks"], 0);
    assert_eq!(body["stale_chunks"], 0);
}

#[tokio::test]
async fn kb_re_embed_dry_run_on_empty_store_writes_nothing() {
    let h = start_harness(|_store| Box::pin(async move {})).await;

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{}/api/v1/kb/re-embed", h.base_url))
        .json(&serde_json::json!({
            "include_current": false,
            "dry_run": true,
            "batch_size": 50,
        }))
        .send()
        .await
        .expect("request");
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.expect("json body");
    assert_eq!(body["chunks_re_embedded"], 0);
    assert_eq!(body["total_chunks_examined"], 0);
    assert!(body["errors"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn kb_search_with_empty_query_returns_400() {
    let h = start_harness(|_store| Box::pin(async move {})).await;

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("{}/api/v1/kb/search", h.base_url))
        .json(&serde_json::json!({ "query": "   " }))
        .send()
        .await
        .expect("request");
    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.expect("json body");
    assert_eq!(body["error"], "bad_request");
}

#[tokio::test]
async fn kb_routes_require_auth_when_bearer_enabled() {
    let h = start_harness_with_auth(true, &["test_token".into()], |_store| {
        Box::pin(async move {})
    })
    .await;

    let unauth = reqwest::get(format!("{}/api/v1/kb/documents", h.base_url))
        .await
        .expect("request");
    assert_eq!(unauth.status(), 401);
    let body: Value = unauth.json().await.expect("json body");
    assert_eq!(body["error"], "unauthorized");

    let client = reqwest::Client::new();
    let ok = client
        .get(format!("{}/api/v1/kb/documents", h.base_url))
        .header("Authorization", "Bearer test_token")
        .send()
        .await
        .expect("request");
    assert_eq!(ok.status(), 200);
}

#[tokio::test]
async fn kb_ingest_missing_file_field_returns_400() {
    let h = start_harness(|_store| Box::pin(async move {})).await;

    let client = reqwest::Client::new();
    let form = reqwest::multipart::Form::new().text("title", "no file attached");
    let resp = client
        .post(format!("{}/api/v1/kb/documents", h.base_url))
        .multipart(form)
        .send()
        .await
        .expect("request");
    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.expect("json body");
    assert_eq!(body["error"], "bad_request");
    assert!(
        body["detail"]
            .as_str()
            .is_some_and(|s| s.contains("'file' field is required")),
        "detail should mention missing file: {body}"
    );
}
