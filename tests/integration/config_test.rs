use datavault::store::{GraphBackend, LexicalBackend, MetadataBackend, VectorBackend};
use datavault::KbConfig;

use crate::common::ENV_LOCK;

// Process-wide guard lives in `crate::common::ENV_LOCK` so every
// test module in this binary serializes against the SAME mutex. Per-file
// statics only serialize within their own module — cross-module tests
// (config + embed + retrieve) all mutate `KB_*`/`OPENROUTER_API_KEY` and
// would race without a shared lock.

/// RAII guard that removes the listed env vars on drop. Ensures cleanup
/// still runs if an assertion panics between `set_var` and the end of
/// the test — without this the env var leaks process-wide AND the
/// `ENV_LOCK` mutex becomes poisoned, breaking every subsequent test.
struct EnvGuard(Vec<&'static str>);
impl Drop for EnvGuard {
    fn drop(&mut self) {
        for k in &self.0 {
            // SAFETY: single-threaded access serialized via ENV_LOCK above.
            unsafe {
                std::env::remove_var(k);
            }
        }
    }
}

#[test]
fn defaults_match_ts_kb() {
    // Tolerate a poisoned mutex: poisoning means an earlier test panicked
    // while holding the lock, but the env state is already restored by
    // each test's `EnvGuard` drop, so the protected state is sound. Without
    // this, an unrelated assertion failure cascades as a misleading
    // "poisoned mutex" panic here.
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Ensure no KB_* / DATAVAULT_* env vars leak into the test.
    for (k, _) in std::env::vars() {
        if k.starts_with("KB_") || k.starts_with("DATAVAULT_") {
            unsafe {
                std::env::remove_var(&k);
            }
        }
    }
    let cfg = KbConfig::from_env().expect("default config");

    assert_eq!(cfg.extract_primary, "smart");
    assert_eq!(cfg.extract_fallback, "unpdf");
    assert_eq!(cfg.embedding_model, "qwen/qwen3-embedding-8b");
    assert_eq!(cfg.embedding_dim, 4096);
    assert_eq!(cfg.default_max_chunks, 8);
    assert!(!cfg.rerank_enabled);
    assert_eq!(cfg.rerank_model, "openai/gpt-4.1-nano");
    assert_eq!(cfg.rerank_initial_k, 20);
    assert_eq!(cfg.rerank_final_k, 5);
    assert!(cfg.hybrid_bm25_enabled);
    assert!(!cfg.contextual_retrieval_enabled);
    assert!(!cfg.query_expansion_enabled);
    assert_eq!(cfg.query_expansion_paraphrases, 3);
    assert!(!cfg.standalone_query_enabled);
    assert_eq!(
        cfg.embedding_base_url,
        "https://openrouter.ai/api/v1/embeddings"
    );
    assert_eq!(
        cfg.extract_vision_base_url,
        "https://openrouter.ai/api/v1/chat/completions"
    );
    assert_eq!(
        cfg.openrouter_chat_url,
        "https://openrouter.ai/api/v1/chat/completions"
    );

    // Phase 4 — backend selection defaults: all-SQLite, no graph.
    assert_eq!(cfg.metadata_backend, MetadataBackend::Sqlite);
    assert_eq!(cfg.vector_backend, VectorBackend::Sqlite);
    assert_eq!(cfg.lexical_backend, LexicalBackend::Sqlite);
    assert_eq!(cfg.graph_backend, GraphBackend::None);
    assert!(cfg.postgres_url.is_none());
    assert_eq!(cfg.qdrant_url, "http://localhost:6334");
    assert_eq!(cfg.qdrant_collection, "datavault_chunks");
    assert_eq!(cfg.quickwit_url, "http://localhost:7280");
    assert_eq!(cfg.quickwit_index, "datavault_lexical");
    assert_eq!(cfg.falkordb_url, "redis://localhost:6379");
    assert_eq!(cfg.falkordb_graph, "datavault_graph");
    assert!(cfg.tantivy_path.is_none());
    assert!(cfg.lancedb_path.is_none());
    assert!(cfg.cozo_path.is_none());
    assert!(cfg.zvec_path.is_none());
}

#[test]
fn backend_env_overrides_apply() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard(vec![
        "DATAVAULT_METADATA_BACKEND",
        "DATAVAULT_VECTOR_BACKEND",
        "DATAVAULT_LEXICAL_BACKEND",
        "DATAVAULT_GRAPH_BACKEND",
        "DATAVAULT_POSTGRES_URL",
        "DATAVAULT_QDRANT_URL",
    ]);
    unsafe {
        std::env::set_var("DATAVAULT_METADATA_BACKEND", "postgres");
        std::env::set_var("DATAVAULT_VECTOR_BACKEND", "qdrant");
        std::env::set_var("DATAVAULT_LEXICAL_BACKEND", "tantivy");
        std::env::set_var("DATAVAULT_GRAPH_BACKEND", "cozo");
        std::env::set_var(
            "DATAVAULT_POSTGRES_URL",
            "postgres://u:p@example.invalid:5432/db",
        );
        std::env::set_var("DATAVAULT_QDRANT_URL", "http://qdrant.invalid:6334");
    }
    let cfg = KbConfig::from_env().expect("env config");
    assert_eq!(cfg.metadata_backend, MetadataBackend::Postgres);
    assert_eq!(cfg.vector_backend, VectorBackend::Qdrant);
    assert_eq!(cfg.lexical_backend, LexicalBackend::Tantivy);
    assert_eq!(cfg.graph_backend, GraphBackend::Cozo);
    assert_eq!(
        cfg.postgres_url.as_deref(),
        Some("postgres://u:p@example.invalid:5432/db")
    );
    assert_eq!(cfg.qdrant_url, "http://qdrant.invalid:6334");
}

#[test]
fn unknown_backend_returns_error() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard(vec!["DATAVAULT_METADATA_BACKEND"]);
    unsafe {
        std::env::set_var("DATAVAULT_METADATA_BACKEND", "nonesuch");
    }
    let result = KbConfig::from_env();
    assert!(
        result.is_err(),
        "unknown backend value must surface as KbError::Config"
    );
}

#[test]
fn env_overrides_apply() {
    let _guard = ENV_LOCK.lock().unwrap();
    let _env = EnvGuard(vec![
        "KB_EMBEDDING_MODEL",
        "KB_EMBEDDING_DIM",
        "KB_HYBRID_BM25_ENABLED",
    ]);
    unsafe {
        std::env::set_var("KB_EMBEDDING_MODEL", "voyage/voyage-3");
        std::env::set_var("KB_EMBEDDING_DIM", "1024");
        std::env::set_var("KB_HYBRID_BM25_ENABLED", "false");
    }
    let cfg = KbConfig::from_env().expect("env config");
    assert_eq!(cfg.embedding_model, "voyage/voyage-3");
    assert_eq!(cfg.embedding_dim, 1024);
    assert!(!cfg.hybrid_bm25_enabled);
    // Cleanup runs via EnvGuard::drop, even on assertion panic above.
}

#[test]
fn invalid_int_returns_error() {
    let _guard = ENV_LOCK.lock().unwrap();
    let _env = EnvGuard(vec!["KB_EMBEDDING_DIM"]);
    unsafe {
        std::env::set_var("KB_EMBEDDING_DIM", "not-a-number");
    }
    let result = KbConfig::from_env();
    assert!(result.is_err());
    // Cleanup runs via EnvGuard::drop.
}
