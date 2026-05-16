use crate::store::{GraphBackend, LexicalBackend, MetadataBackend, VectorBackend};
use crate::{KbError, KbResult};
use std::env;
use std::path::PathBuf;

// Field shape mirrors TS `RagConfig` 1:1 for env-var parity. The four
// `*_enabled` bools are independent feature toggles, not a state machine,
// so the clippy::pedantic suggestion to collapse them does not apply here.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct KbConfig {
    pub extract_primary: String,
    pub extract_fallback: String,
    pub extract_smart_fallback: String,
    pub embedding_model: String,
    pub embedding_dim: usize,
    pub default_max_chunks: usize,
    pub rerank_enabled: bool,
    pub rerank_provider: String,
    pub rerank_model: String,
    pub rerank_initial_k: usize,
    pub rerank_final_k: usize,
    pub hybrid_bm25_enabled: bool,
    pub contextual_retrieval_enabled: bool,
    pub contextual_retrieval_model: String,
    pub query_expansion_enabled: bool,
    pub query_expansion_model: String,
    pub query_expansion_paraphrases: usize,
    pub standalone_query_enabled: bool,
    pub extract_vision_base_url: String,
    pub extract_vision_api_key: String,
    pub extract_mineru_base_url: String,
    pub embedding_base_url: String,
    pub embedding_api_key: String,
    pub embed_batch_size: usize,
    pub embed_concurrency: usize,
    pub query_embed_cache_size: usize,
    pub query_embed_cache_ttl_ms: u64,
    /// OpenRouter chat-completions endpoint shared by query_expansion,
    /// contextual retrieval, and standalone_query rewriter. Reads
    /// `KB_OPENROUTER_CHAT_URL` from env; tests + on-prem deployments
    /// override this. Mirrors the same env-override pattern as
    /// `KB_EMBEDDING_BASE_URL`.
    pub openrouter_chat_url: String,

    // ───────────────────────── Phase 4 (v0.2): backend selection ─────────
    /// Which [`crate::store::MetadataStore`] impl to wire into
    /// [`crate::store::DataLayer`]. Default `Sqlite`.
    pub metadata_backend: MetadataBackend,
    /// Which [`crate::store::VectorStore`] impl to wire into
    /// [`crate::store::DataLayer`]. Default `Sqlite`.
    pub vector_backend: VectorBackend,
    /// Which [`crate::store::LexicalStore`] impl to wire into
    /// [`crate::store::DataLayer`]. Default `Sqlite`.
    pub lexical_backend: LexicalBackend,
    /// Which optional [`crate::store::GraphStore`] impl to attach.
    /// Default `None` (graph slot stays empty).
    pub graph_backend: GraphBackend,

    /// PostgreSQL connect URL (`postgres://user:pass@host:port/db`).
    /// Required when `metadata_backend == Postgres`.
    pub postgres_url: Option<String>,
    /// Qdrant gRPC endpoint. Defaults to `http://localhost:6334`.
    pub qdrant_url: String,
    /// Qdrant collection name. Defaults to `datavault_chunks`.
    pub qdrant_collection: String,
    /// Quickwit REST endpoint. Defaults to `http://localhost:7280`.
    pub quickwit_url: String,
    /// Quickwit index id. Defaults to `datavault_lexical`.
    pub quickwit_index: String,
    /// FalkorDB Redis URL. Defaults to `redis://localhost:6379`.
    pub falkordb_url: String,
    /// FalkorDB graph name. Defaults to `datavault_graph`.
    pub falkordb_graph: String,
    /// Tantivy index directory. Defaults to `<db_path.parent()>/tantivy/`.
    pub tantivy_path: Option<PathBuf>,
    /// LanceDB dataset path. Defaults to `<db_path.parent()>/lancedb/`.
    pub lancedb_path: Option<PathBuf>,
    /// Cozo path. Reserved for the future persistent variant — v0.2 always
    /// uses Cozo's in-memory engine and ignores this field.
    pub cozo_path: Option<PathBuf>,
    /// Zvec collection path. Defaults to `<db_path.parent()>/zvec/`.
    pub zvec_path: Option<PathBuf>,
}

impl KbConfig {
    pub fn from_env() -> KbResult<Self> {
        Ok(Self {
            extract_primary: env::var("KB_EXTRACT_PRIMARY").unwrap_or_else(|_| "smart".into()),
            extract_fallback: env::var("KB_EXTRACT_FALLBACK").unwrap_or_else(|_| "unpdf".into()),
            extract_smart_fallback: env::var("KB_EXTRACT_SMART_FALLBACK")
                .unwrap_or_else(|_| "openai/gpt-4.1-nano".into()),
            embedding_model: env::var("KB_EMBEDDING_MODEL")
                .unwrap_or_else(|_| "qwen/qwen3-embedding-8b".into()),
            embedding_dim: parse_env::<usize>("KB_EMBEDDING_DIM", 4096)?,
            default_max_chunks: parse_env::<usize>("KB_DEFAULT_MAX_CHUNKS", 8)?,
            rerank_enabled: env::var("KB_RERANK_ENABLED").as_deref() == Ok("true"),
            rerank_provider: env::var("KB_RERANK_PROVIDER").unwrap_or_default(),
            rerank_model: env::var("KB_RERANK_MODEL")
                .unwrap_or_else(|_| "openai/gpt-4.1-nano".into()),
            rerank_initial_k: parse_env::<usize>("KB_RERANK_INITIAL_K", 20)?,
            rerank_final_k: parse_env::<usize>("KB_RERANK_FINAL_K", 5)?,
            hybrid_bm25_enabled: env::var("KB_HYBRID_BM25_ENABLED").as_deref() != Ok("false"),
            contextual_retrieval_enabled: env::var("KB_CONTEXTUAL_RETRIEVAL_ENABLED").as_deref()
                == Ok("true"),
            contextual_retrieval_model: env::var("KB_CONTEXTUAL_RETRIEVAL_MODEL")
                .unwrap_or_else(|_| "openai/gpt-4.1-nano".into()),
            query_expansion_enabled: env::var("KB_QUERY_EXPANSION_ENABLED").as_deref()
                == Ok("true"),
            query_expansion_model: env::var("KB_QUERY_EXPANSION_MODEL")
                .unwrap_or_else(|_| "openai/gpt-4.1-nano".into()),
            query_expansion_paraphrases: parse_env::<usize>("KB_QUERY_EXPANSION_PARAPHRASES", 3)?,
            standalone_query_enabled: env::var("KB_STANDALONE_QUERY_ENABLED").as_deref()
                == Ok("true"),
            extract_vision_base_url: env::var("KB_EXTRACT_VISION_BASE_URL")
                .unwrap_or_else(|_| "https://openrouter.ai/api/v1/chat/completions".into()),
            extract_vision_api_key: env::var("KB_EXTRACT_VISION_API_KEY").unwrap_or_default(),
            extract_mineru_base_url: env::var("KB_EXTRACT_MINERU_BASE_URL").unwrap_or_default(),
            embedding_base_url: env::var("KB_EMBEDDING_BASE_URL")
                .unwrap_or_else(|_| "https://openrouter.ai/api/v1/embeddings".into()),
            embedding_api_key: env::var("KB_EMBEDDING_API_KEY").unwrap_or_default(),
            embed_batch_size: parse_env::<usize>("KB_EMBED_BATCH_SIZE", 128)?,
            embed_concurrency: parse_env::<usize>("KB_EMBED_CONCURRENCY", 4)?,
            query_embed_cache_size: parse_env::<usize>("KB_QUERY_EMBED_CACHE_SIZE", 256)?,
            query_embed_cache_ttl_ms: parse_env::<u64>(
                "KB_QUERY_EMBED_CACHE_TTL_MS",
                5 * 60 * 1_000,
            )?,
            openrouter_chat_url: env::var("KB_OPENROUTER_CHAT_URL")
                .unwrap_or_else(|_| "https://openrouter.ai/api/v1/chat/completions".into()),
            metadata_backend: parse_backend("DATAVAULT_METADATA_BACKEND")?,
            vector_backend: parse_backend("DATAVAULT_VECTOR_BACKEND")?,
            lexical_backend: parse_backend("DATAVAULT_LEXICAL_BACKEND")?,
            graph_backend: parse_backend("DATAVAULT_GRAPH_BACKEND")?,
            postgres_url: optional_var("DATAVAULT_POSTGRES_URL"),
            qdrant_url: env::var("DATAVAULT_QDRANT_URL")
                .unwrap_or_else(|_| "http://localhost:6334".into()),
            qdrant_collection: env::var("DATAVAULT_QDRANT_COLLECTION")
                .unwrap_or_else(|_| "datavault_chunks".into()),
            quickwit_url: env::var("DATAVAULT_QUICKWIT_URL")
                .unwrap_or_else(|_| "http://localhost:7280".into()),
            quickwit_index: env::var("DATAVAULT_QUICKWIT_INDEX")
                .unwrap_or_else(|_| "datavault_lexical".into()),
            falkordb_url: env::var("DATAVAULT_FALKORDB_URL")
                .unwrap_or_else(|_| "redis://localhost:6379".into()),
            falkordb_graph: env::var("DATAVAULT_FALKORDB_GRAPH")
                .unwrap_or_else(|_| "datavault_graph".into()),
            tantivy_path: optional_var("DATAVAULT_TANTIVY_PATH").map(PathBuf::from),
            lancedb_path: optional_var("DATAVAULT_LANCEDB_PATH").map(PathBuf::from),
            cozo_path: optional_var("DATAVAULT_COZO_PATH").map(PathBuf::from),
            zvec_path: optional_var("DATAVAULT_ZVEC_PATH").map(PathBuf::from),
        })
    }

    /// Resolve an endpoint API key — falls back to `OPENROUTER_API_KEY` when the
    /// per-endpoint override is empty. Mirrors `resolveApiKey` in TS config.ts.
    pub fn resolve_key(override_key: &str) -> String {
        if !override_key.is_empty() {
            return override_key.into();
        }
        env::var("OPENROUTER_API_KEY").unwrap_or_default()
    }
}

/// Parse an env var as `T` (any `FromStr`), returning `fallback` when the
/// var is unset or empty. Using a generic over `T` instead of always
/// returning `usize` avoids a silent truncation on 32-bit targets when a
/// caller widens to `u64` via `as` (rantaiclaw supports RPi peripherals, so
/// 32-bit is reachable). Parse failure surfaces as `KbError::Config`.
fn parse_env<T>(key: &str, fallback: T) -> KbResult<T>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    match env::var(key) {
        Ok(raw) if !raw.is_empty() => raw.parse::<T>().map_err(|e| {
            KbError::Config(format!(
                "{key} must be parseable as {}, got {raw:?}: {e}",
                std::any::type_name::<T>()
            ))
        }),
        _ => Ok(fallback),
    }
}

/// Parse a backend-selection env var into the requested enum (`T`),
/// returning `T::default()` on unset/empty. Unknown values become a
/// `KbError::Config` instead of a panic, matching the policy for
/// numeric env vars above.
fn parse_backend<T>(key: &str) -> KbResult<T>
where
    T: std::str::FromStr + Default,
    T::Err: std::fmt::Display,
{
    match env::var(key) {
        Ok(raw) if !raw.is_empty() => raw
            .parse::<T>()
            .map_err(|e| KbError::Config(format!("{key}: {e}"))),
        _ => Ok(T::default()),
    }
}

/// Read an env var, returning `None` for unset or empty values. Useful
/// for optional connection strings / path overrides where an explicit
/// empty string should NOT be treated as a configured value.
fn optional_var(key: &str) -> Option<String> {
    match env::var(key) {
        Ok(v) if !v.is_empty() => Some(v),
        _ => None,
    }
}
