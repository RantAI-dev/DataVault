//! Integration tests for the Postgres-backed `MetadataStore` impl.
//!
//! Every test is `#[ignore]`-gated because they require a running
//! Postgres server (provided by the repo-root `docker-compose.dev.yml`).
//! Bring the service up via `docker compose -f docker-compose.dev.yml
//! up -d postgres` and run with:
//!
//! ```text
//! cargo test --features postgres-backend -- --ignored
//! ```
//!
//! Each test:
//! 1. Reads the connect URL from `DATAVAULT_TEST_PG_URL` (or the
//!    docker-compose default).
//! 2. Uses a UUID-suffixed doc id so concurrent runs don't collide on
//!    PK. The schema migration is shared (idempotent CREATE IF NOT
//!    EXISTS), so we don't truncate — tests target their own rows.

use chrono::Utc;
use uuid::Uuid;

use datavault::store::postgres::PgMetadataStore;
use datavault::store::MetadataStore;
use datavault::{Document, DocumentId};

fn test_url() -> String {
    std::env::var("DATAVAULT_TEST_PG_URL")
        .unwrap_or_else(|_| "postgres://datavault:datavault@localhost:5432/datavault_test".into())
}

fn sample_doc(id: &str, title: &str, org: Option<&str>) -> Document {
    Document {
        id: DocumentId(id.into()),
        title: title.into(),
        content: format!("body of {title}"),
        categories: vec!["FAQ".into(), "DOCS".into()],
        subcategory: Some("user_guide".into()),
        metadata: serde_json::json!({"source": "pg-test", "tag": title}),
        s3_key: None,
        file_type: None,
        mime_type: None,
        file_size: None,
        organization_id: org.map(String::from),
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

/// Bring up a connected store. Test-id namespace is per-call so parallel
/// `cargo test --ignored` runs don't trample each other.
async fn connect() -> PgMetadataStore {
    PgMetadataStore::connect(&test_url()).await.expect(
        "DATAVAULT_TEST_PG_URL must point at a running Postgres — \
         bring it up via docker-compose.dev.yml",
    )
}

fn fresh_id(stem: &str) -> String {
    format!("rantai_pg_{stem}_{}", Uuid::new_v4().simple())
}

#[tokio::test]
#[ignore = "requires running PostgreSQL at DATAVAULT_TEST_PG_URL"]
async fn pg_create_get_document_roundtrip() {
    let store = connect().await;
    let id = fresh_id("rt");
    let doc = sample_doc(&id, "RT Doc", Some("rantai_org_pg"));
    store.create_document(&doc).await.unwrap();

    let got = store
        .get_document(&doc.id)
        .await
        .unwrap()
        .expect("freshly inserted doc must exist");
    assert_eq!(got.id.0, doc.id.0);
    assert_eq!(got.title, "RT Doc");
    assert_eq!(got.categories, vec!["FAQ".to_string(), "DOCS".to_string()]);
    assert_eq!(got.subcategory.as_deref(), Some("user_guide"));
    assert_eq!(got.metadata, doc.metadata);
    assert_eq!(got.organization_id.as_deref(), Some("rantai_org_pg"));

    // Cleanup so the row doesn't linger across runs.
    store.delete_document(&doc.id, false).await.unwrap();
}

#[tokio::test]
#[ignore = "requires running PostgreSQL at DATAVAULT_TEST_PG_URL"]
async fn pg_soft_delete_hides_from_get() {
    let store = connect().await;
    let id = fresh_id("soft");
    let doc = sample_doc(&id, "Soft Doc", None);
    store.create_document(&doc).await.unwrap();

    store.delete_document(&doc.id, true).await.unwrap();
    let got = store.get_document(&doc.id).await.unwrap();
    assert!(
        got.is_none(),
        "soft-deleted doc must be hidden from get_document"
    );

    // Hard cleanup.
    store.delete_document(&doc.id, false).await.unwrap();
}

#[tokio::test]
#[ignore = "requires running PostgreSQL at DATAVAULT_TEST_PG_URL"]
async fn pg_hard_delete_removes_row() {
    let store = connect().await;
    let id = fresh_id("hard");
    let doc = sample_doc(&id, "Hard Doc", None);
    store.create_document(&doc).await.unwrap();
    store.delete_document(&doc.id, false).await.unwrap();

    // After hard delete, re-listing without an org filter should not
    // surface the doc id under any path.
    let listed = store.list_documents(None).await.unwrap();
    assert!(
        !listed.iter().any(|d| d.id.0 == doc.id.0),
        "hard-deleted doc must not appear in list_documents"
    );
}

#[tokio::test]
#[ignore = "requires running PostgreSQL at DATAVAULT_TEST_PG_URL"]
async fn pg_list_documents_filters_by_organization() {
    let store = connect().await;
    let org_a = format!("rantai_org_a_{}", Uuid::new_v4().simple());
    let org_b = format!("rantai_org_b_{}", Uuid::new_v4().simple());

    let id_a1 = fresh_id("a1");
    let id_a2 = fresh_id("a2");
    let id_b1 = fresh_id("b1");

    store
        .create_document(&sample_doc(&id_a1, "A1", Some(&org_a)))
        .await
        .unwrap();
    store
        .create_document(&sample_doc(&id_a2, "A2", Some(&org_a)))
        .await
        .unwrap();
    store
        .create_document(&sample_doc(&id_b1, "B1", Some(&org_b)))
        .await
        .unwrap();

    let a = store.list_documents(Some(&org_a)).await.unwrap();
    let a_ids: Vec<String> = a.iter().map(|d| d.id.0.clone()).collect();
    assert!(a_ids.contains(&id_a1), "A1 in org_a list");
    assert!(a_ids.contains(&id_a2), "A2 in org_a list");
    assert!(!a_ids.contains(&id_b1), "B1 must NOT leak into org_a list");

    // Cleanup.
    for id in [&id_a1, &id_a2, &id_b1] {
        store
            .delete_document(&DocumentId(id.clone()), false)
            .await
            .unwrap();
    }
}

#[tokio::test]
#[ignore = "requires running PostgreSQL at DATAVAULT_TEST_PG_URL"]
async fn pg_record_retrieval_hits_increments_counts() {
    let store = connect().await;
    let id_1 = fresh_id("hit1");
    let id_2 = fresh_id("hit2");
    store
        .create_document(&sample_doc(&id_1, "Hit1", None))
        .await
        .unwrap();
    store
        .create_document(&sample_doc(&id_2, "Hit2", None))
        .await
        .unwrap();

    let docs = [DocumentId(id_1.clone()), DocumentId(id_2.clone())];
    store.record_retrieval_hits(&docs).await.unwrap();
    store.record_retrieval_hits(&docs[..1]).await.unwrap();

    let d1 = store
        .get_document(&DocumentId(id_1.clone()))
        .await
        .unwrap()
        .unwrap();
    let d2 = store
        .get_document(&DocumentId(id_2.clone()))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(d1.retrieval_count, 2, "id_1 hit twice");
    assert_eq!(d2.retrieval_count, 1, "id_2 hit once");
    assert!(
        d1.last_retrieved_at.is_some(),
        "last_retrieved_at must be set after a hit"
    );

    // Cleanup.
    for id in [&id_1, &id_2] {
        store
            .delete_document(&DocumentId(id.clone()), false)
            .await
            .unwrap();
    }
}

#[tokio::test]
#[ignore = "requires running PostgreSQL at DATAVAULT_TEST_PG_URL"]
async fn pg_get_documents_batch_returns_in_order() {
    let store = connect().await;
    let id_a = fresh_id("batch_a");
    let id_b = fresh_id("batch_b");
    let id_c = fresh_id("batch_c");
    let id_missing = fresh_id("batch_missing"); // never created

    for (id, title) in [(&id_a, "BA"), (&id_b, "BB"), (&id_c, "BC")] {
        store
            .create_document(&sample_doc(id, title, None))
            .await
            .unwrap();
    }

    // Request in a deliberately non-insert order — batch must preserve
    // the requested order.
    let asked = vec![
        DocumentId(id_c.clone()),
        DocumentId(id_missing.clone()),
        DocumentId(id_a.clone()),
        DocumentId(id_b.clone()),
    ];
    let got = store.get_documents_batch(&asked).await.unwrap();
    let got_ids: Vec<String> = got.iter().map(|d| d.id.0.clone()).collect();
    assert_eq!(
        got_ids,
        vec![id_c.clone(), id_a.clone(), id_b.clone()],
        "batch must preserve requested id order and skip missing ids"
    );

    // Cleanup.
    for id in [&id_a, &id_b, &id_c] {
        store
            .delete_document(&DocumentId(id.clone()), false)
            .await
            .unwrap();
    }
}
