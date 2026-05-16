//! Integration tests for the runtime backend factory (`Phase 4` of v0.2).
//!
//! These tests exercise `build_data_layer`'s dispatch logic + the
//! embedded backends. They deliberately avoid the server-mode backends
//! (Postgres/Qdrant/Quickwit/FalkorDB) — those still live in their own
//! `#[ignore]`-gated suites because they need docker services. The
//! single exception is the "postgres selected without URL" error path,
//! which is verified WITHOUT actually connecting (the factory short-
//! circuits on the missing env var before touching the wire).
//!
//! Env hygiene: every test takes the shared `ENV_LOCK` mutex and uses
//! the local `EnvGuard` RAII pattern to ensure `DATAVAULT_*` vars are
//! removed on drop, even if an assertion panics. Without this two tests
//! mutating env in parallel would race each other across modules in the
//! same test binary.

use std::path::Path;

use chrono::Utc;
use tempfile::TempDir;

use datavault::store::build_data_layer;
use datavault::{Document, DocumentId, KbConfig};

use crate::common::ENV_LOCK;

/// All Phase 4 env vars the factory consults. Listed once so the
/// per-test `EnvGuard` only has to spell them once.
const ALL_BACKEND_VARS: &[&str] = &[
    "DATAVAULT_METADATA_BACKEND",
    "DATAVAULT_VECTOR_BACKEND",
    "DATAVAULT_LEXICAL_BACKEND",
    "DATAVAULT_GRAPH_BACKEND",
    "DATAVAULT_POSTGRES_URL",
    "DATAVAULT_QDRANT_URL",
    "DATAVAULT_QDRANT_COLLECTION",
    "DATAVAULT_QUICKWIT_URL",
    "DATAVAULT_QUICKWIT_INDEX",
    "DATAVAULT_FALKORDB_URL",
    "DATAVAULT_FALKORDB_GRAPH",
    "DATAVAULT_TANTIVY_PATH",
    "DATAVAULT_LANCEDB_PATH",
    "DATAVAULT_COZO_PATH",
    "DATAVAULT_ZVEC_PATH",
];

struct EnvGuard(&'static [&'static str]);
impl Drop for EnvGuard {
    fn drop(&mut self) {
        for k in self.0 {
            // SAFETY: serialized via ENV_LOCK above; remove never panics.
            unsafe {
                std::env::remove_var(k);
            }
        }
    }
}

fn clear_backend_env() {
    for k in ALL_BACKEND_VARS {
        // SAFETY: caller holds ENV_LOCK.
        unsafe {
            std::env::remove_var(k);
        }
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
        organization_id: Some("rantaiclaw_factory_org".into()),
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

/// Default path: no DATAVAULT_*_BACKEND set → all-Sqlite stack.
/// Verifies the fast-path (single SqliteStore cloned across the three
/// mandatory trait slots) and that the graph slot stays empty.
#[tokio::test]
async fn factory_defaults_to_all_sqlite() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = EnvGuard(ALL_BACKEND_VARS);
    clear_backend_env();

    let tmp = TempDir::new().unwrap();
    let cfg = KbConfig::from_env().expect("clean env config");
    let dl = build_data_layer(&cfg, &tmp.path().join("kb.db"))
        .await
        .expect("default factory must succeed");

    let doc = sample_doc("rantaiclaw_factory_default", "Default Sqlite Stack");
    dl.metadata.create_document(&doc).await.unwrap();
    assert!(
        dl.metadata.get_document(&doc.id).await.unwrap().is_some(),
        "doc must round-trip through metadata store"
    );
    assert!(dl.graph.is_none(), "default config attaches no graph store");
}

/// `DATAVAULT_METADATA_BACKEND=postgres` without `DATAVAULT_POSTGRES_URL`
/// must surface a clear config error naming the missing env var — and
/// must NOT silently fall back to SQLite. We assert on the error
/// substring rather than the exact wording so a future copy-edit
/// doesn't break the test.
#[tokio::test]
async fn factory_errors_clearly_when_postgres_selected_without_url() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = EnvGuard(ALL_BACKEND_VARS);
    clear_backend_env();
    // SAFETY: serialized via ENV_LOCK.
    unsafe {
        std::env::set_var("DATAVAULT_METADATA_BACKEND", "postgres");
    }

    let cfg = KbConfig::from_env().expect("env config parses");
    let result = build_data_layer(&cfg, Path::new("/tmp/datavault_factory_pg.db")).await;
    // `DataLayer` doesn't implement `Debug` (Arc<dyn Trait> doesn't), so we
    // can't use `expect_err`. Match the Err arm explicitly instead.
    let err = match result {
        Err(e) => e,
        Ok(_) => panic!("postgres without URL must fail; got Ok(DataLayer)"),
    };
    let msg = format!("{err}");
    // Two acceptable failure modes:
    //  (a) feature compiled in → "DATAVAULT_POSTGRES_URL required ..."
    //  (b) feature NOT compiled in → "postgres-backend Cargo feature is not enabled"
    // Both are correct fail-fast behavior; neither is a silent SQLite
    // fallback. We accept either substring.
    assert!(
        msg.contains("POSTGRES_URL") || msg.contains("postgres-backend"),
        "error must name the postgres env var or the missing feature, got: {msg}"
    );
}

/// Unknown backend value in env → `KbConfig::from_env` rejects it.
/// Catches typos at parse time, before any factory dispatch runs.
#[tokio::test]
async fn factory_rejects_unknown_backend_value_via_config() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = EnvGuard(ALL_BACKEND_VARS);
    clear_backend_env();
    // SAFETY: serialized via ENV_LOCK.
    unsafe {
        std::env::set_var("DATAVAULT_VECTOR_BACKEND", "definitelynotabackend");
    }
    let result = KbConfig::from_env();
    assert!(
        result.is_err(),
        "unknown DATAVAULT_VECTOR_BACKEND must surface as KbError::Config",
    );
}

// ────────────────────────────────────────────────────────────────────────────
// Feature-gated mix-and-match tests — only compile when the relevant
// embedded backend is compiled in. Each test selects ONE non-default
// backend at a time so the failure is easy to localize.
// ────────────────────────────────────────────────────────────────────────────

/// SQLite metadata + Tantivy lexical: classic hybrid where you want
/// faster BM25 than SQLite FTS5 without leaving the embedded world.
#[cfg(feature = "tantivy-backend")]
#[tokio::test]
async fn factory_can_mix_sqlite_metadata_with_tantivy_lexical() {
    use datavault::{ChunkId, DocumentId};

    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = EnvGuard(ALL_BACKEND_VARS);
    clear_backend_env();
    // SAFETY: serialized via ENV_LOCK.
    unsafe {
        std::env::set_var("DATAVAULT_LEXICAL_BACKEND", "tantivy");
    }

    let tmp = TempDir::new().unwrap();
    let cfg = KbConfig::from_env().expect("env config");
    let dl = build_data_layer(&cfg, &tmp.path().join("kb.db"))
        .await
        .expect("factory must build mixed Sqlite+Tantivy stack");

    let doc_id = DocumentId("rantaiclaw_factory_mix_doc".into());
    let chunk_id = ChunkId("rantaiclaw_factory_mix_doc_0".into());
    dl.lexical
        .index_chunk(&chunk_id, &doc_id, "the quick brown fox jumps")
        .await
        .unwrap();
    dl.lexical.commit().await.unwrap();
    let hits = dl.lexical.bm25_search("fox", 10).await.unwrap();
    assert_eq!(hits.len(), 1, "exactly one tantivy hit for 'fox'");
    assert_eq!(hits[0].id.0, chunk_id.0);
}

/// `DATAVAULT_GRAPH_BACKEND=cozo` attaches an in-memory Cozo store to
/// the optional graph slot. We round-trip an entity to confirm the
/// store is functional, not just present.
#[cfg(feature = "cozo-backend")]
#[tokio::test]
async fn factory_attaches_cozo_graph_store() {
    use datavault::types::{Entity, EntityId};
    use datavault::{ChunkId, DocumentId};

    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = EnvGuard(ALL_BACKEND_VARS);
    clear_backend_env();
    // SAFETY: serialized via ENV_LOCK.
    unsafe {
        std::env::set_var("DATAVAULT_GRAPH_BACKEND", "cozo");
    }

    let tmp = TempDir::new().unwrap();
    let cfg = KbConfig::from_env().expect("env config");
    let dl = build_data_layer(&cfg, &tmp.path().join("kb.db"))
        .await
        .expect("factory must build Sqlite+Cozo stack");

    let graph = dl
        .graph
        .as_ref()
        .expect("DATAVAULT_GRAPH_BACKEND=cozo must populate the graph slot");

    let entity = Entity {
        id: EntityId("rantaiclaw_factory_ent_a".into()),
        name: "Alice".into(),
        entity_type: "Person".into(),
        confidence: 0.9,
        document_id: Some(DocumentId("rantaiclaw_factory_doc".into())),
        chunk_id: Some(ChunkId("rantaiclaw_factory_doc_0".into())),
    };
    graph.upsert_entity(&entity).await.unwrap();
    // Self-link so `neighbors(A, 1)` returns A (Cozo's neighbors walks
    // relations, not nodes — same convention as the cozo_backend tests).
    graph
        .upsert_relation(&entity.id, &entity.id, "self")
        .await
        .unwrap();

    let n = graph.neighbors(&entity.id, 1).await.unwrap();
    let found = n
        .iter()
        .find(|e| e.id.0 == entity.id.0)
        .expect("self-link must surface the entity in neighbors");
    assert_eq!(found.name, "Alice");
}

/// `DATAVAULT_VECTOR_BACKEND=lancedb` swaps in the LanceDB columnar
/// store while keeping Sqlite for metadata and lexical. Verifies the
/// vector trait roundtrips through the LanceDB path.
#[cfg(feature = "lancedb-backend")]
#[tokio::test]
async fn factory_can_swap_vector_to_lancedb() {
    use datavault::store::SearchFilter;
    use datavault::{Chunk, ChunkMetadata, DocumentId};

    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = EnvGuard(ALL_BACKEND_VARS);
    clear_backend_env();
    // SAFETY: serialized via ENV_LOCK.
    unsafe {
        std::env::set_var("DATAVAULT_VECTOR_BACKEND", "lancedb");
        // Keep dim small so the test stays fast.
        std::env::set_var("KB_EMBEDDING_DIM", "4");
    }
    // Also clean the dim override on drop. Stack a tiny guard for it.
    struct DimGuard;
    impl Drop for DimGuard {
        fn drop(&mut self) {
            // SAFETY: ENV_LOCK held by outer test.
            unsafe {
                std::env::remove_var("KB_EMBEDDING_DIM");
            }
        }
    }
    let _dim = DimGuard;

    let tmp = TempDir::new().unwrap();
    let cfg = KbConfig::from_env().expect("env config");
    let dl = build_data_layer(&cfg, &tmp.path().join("kb.db"))
        .await
        .expect("factory must build Sqlite+LanceDB stack");

    let doc_id = DocumentId("rantaiclaw_factory_lance_doc".into());
    let chunks = vec![Chunk {
        content: "alpha chunk".into(),
        metadata: ChunkMetadata {
            document_title: "LanceDB factory doc".into(),
            category: "FAQ".into(),
            subcategory: None,
            section: Some("section_0".into()),
            chunk_index: 0,
            contextual_prefix: None,
        },
    }];
    let mut emb = vec![0.0_f32; 4];
    emb[0] = 1.0;

    dl.vector
        .store_chunks(&doc_id, &chunks, &[emb.clone()], "test/embedder")
        .await
        .unwrap();
    let hits = dl
        .vector
        .search_by_vector(&emb, 4, &SearchFilter::default())
        .await
        .unwrap();
    assert!(
        !hits.is_empty(),
        "LanceDB vector search must return at least the inserted chunk"
    );
    assert_eq!(hits[0].document_id.0, doc_id.0);
}
