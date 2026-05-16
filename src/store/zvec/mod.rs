//! Zvec-backed [`crate::store::VectorStore`] implementation.
//!
//! Zvec is an open-source in-process vector database built on top of
//! Alibaba's Proxima C++ engine, exposed to Rust via the safe
//! `zvec-bindings` crate. It is the fast embedded vector path next to the
//! existing sqlite-vec impl; selection between the two arrives in Phase 4
//! (runtime config).
//!
//! ## Layout
//!
//! - `mod.rs` — public [`ZvecVectorStore`] type + constructors.
//! - `store.rs` — `impl VectorStore for ZvecVectorStore` plus async
//!   wrappers around the underlying sync FFI calls.
//!
//! ## Build requirements
//!
//! `zvec-bindings` pulls in `zvec-sys`, whose build script clones the
//! upstream zvec source from GitHub and builds the C++ Proxima engine
//! with CMake. Compiling this backend therefore requires `cmake`, a
//! C++17 compiler, and `git` on the build host. The crate's `default`
//! build (no `--features zvec-backend`) does not pull these in.
//!
//! ## Metadata strategy — payload (option (b))
//!
//! Zvec exposes a "payload" mechanism: a [`zvec_bindings::Doc`] can carry
//! arbitrary scalar fields alongside its vector. We store every piece of
//! chunk metadata the `VectorStore` trait surfaces — `document_id`,
//! `content`, `section`, `contextual_prefix`, `embedding_model`,
//! `chunk_index`, and the serialized metadata JSON — as Zvec fields,
//! keeping the impl self-contained and avoiding a SQLite sidecar. The
//! cost is that schema migrations now require touching this file when
//! [`crate::types::ChunkMetadata`] gains a field.
//!
//! ## Functional scope (Phase 2)
//!
//! Hot-path operations — [`crate::store::VectorStore::store_chunks`],
//! [`crate::store::VectorStore::search_by_vector`],
//! [`crate::store::VectorStore::delete_chunks_by_document`], and
//! [`crate::store::VectorStore::chunk_count`] — are fully implemented.
//! The remaining trait methods (`count_by_embedding_model`,
//! `list_chunks_for_re_embed`, `update_chunk_embedding`, `chunk_counts`)
//! are stubbed with [`crate::error::KbError::Other`] returns describing
//! the limitation; full coverage waits for Phase 4 once the runtime
//! backend selector lets the orchestrator route maintenance ops to a
//! suitable backend.

use std::path::Path;
use std::sync::Arc;

use zvec_bindings::{
    Collection, CollectionSchema, IndexParams, MetricType, QuantizeType, VectorSchema,
};

use crate::{KbError, KbResult};

mod store;

/// Field names used in the Zvec doc payload. Centralized so the impl can
/// rename them in one place if the underlying schema ever changes; tests
/// also pull through this constant block instead of hard-coding strings.
pub(crate) mod fields {
    pub const VECTOR: &str = "embedding";
    pub const DOCUMENT_ID: &str = "document_id";
    pub const CONTENT: &str = "content";
    pub const SECTION: &str = "section";
    pub const CONTEXTUAL_PREFIX: &str = "contextual_prefix";
    pub const EMBEDDING_MODEL: &str = "embedding_model";
    pub const CHUNK_INDEX: &str = "chunk_index";
    pub const METADATA_JSON: &str = "metadata_json";
}

/// Zvec-backed [`crate::store::VectorStore`]. Wraps a single
/// [`zvec_bindings::Collection`] inside an `Arc` so async methods can
/// hand the handle to `spawn_blocking` without smuggling lifetimes.
/// Collection is already internally thread-safe (`Send + Sync` impls in
/// the crate guard the C++ object's internal mutexes) so we don't add
/// another layer of locking on top.
pub struct ZvecVectorStore {
    pub(crate) collection: Arc<Collection>,
    /// Embedding dimension recorded at open time. Used to fail fast on
    /// dim mismatches before reaching the Zvec write path, matching the
    /// `KbError::DimensionMismatch` contract the SQLite impl provides.
    pub(crate) dim: usize,
}

impl ZvecVectorStore {
    /// Open or create a Zvec collection at `path` with embedding
    /// dimension `dim`. If the directory already contains a collection
    /// the existing schema is preserved (we don't currently verify it
    /// matches `dim` — a future Phase 3 refinement; today an upstream
    /// `Collection::open` succeeds and the first divergent insert is
    /// rejected with the standard `DimensionMismatch` guard).
    pub async fn open(path: impl AsRef<Path>, dim: usize) -> KbResult<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                tokio::fs::create_dir_all(parent).await?;
            }
        }
        if dim == 0 {
            return Err(KbError::Config("zvec embedding_dim must be > 0".into()));
        }
        tokio::fs::create_dir_all(&path).await?;

        tokio::task::spawn_blocking(move || -> KbResult<Self> {
            // Init is idempotent; the underlying zvec library uses a
            // process-wide initialization that's safe to call repeatedly.
            zvec_bindings::init().map_err(|e| KbError::Other(format!("zvec init: {e}")))?;

            // Reopen if the on-disk path already holds a collection;
            // otherwise create + index. We detect by trying open() first.
            let collection = match Collection::open(&path) {
                Ok(c) => c,
                Err(_) => create_with_schema(&path, dim)?,
            };
            Ok(Self {
                collection: Arc::new(collection),
                dim,
            })
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }
}

/// Build a fresh Zvec collection at `path` with the standard schema
/// (one fp32 vector field at `dim` + scalar payload fields) and an HNSW
/// cosine index on the vector field. HNSW with `m=16` / `ef=200` is the
/// widely-used "reasonable default" — fast queries with good recall.
/// Cosine because the rest of the pipeline (sqlite-vec impl, retriever
/// scoring) talks similarity, not Euclidean distance.
fn create_with_schema(path: &Path, dim: usize) -> KbResult<Collection> {
    let mut schema = CollectionSchema::new("datavault_chunks");
    schema
        .add_field(VectorSchema::fp32(fields::VECTOR, dim as u32))
        .map_err(|e| KbError::Other(format!("zvec add vector field: {e}")))?;
    // Scalar payload fields. add_field on a non-vector FieldSchema is
    // also fine — VectorSchema -> FieldSchema conversion lives in the
    // bindings crate.
    use zvec_bindings::schema::FieldSchema;
    schema
        .add_field(FieldSchema::string(fields::DOCUMENT_ID))
        .map_err(|e| KbError::Other(format!("zvec add document_id field: {e}")))?;
    schema
        .add_field(FieldSchema::string(fields::CONTENT))
        .map_err(|e| KbError::Other(format!("zvec add content field: {e}")))?;
    schema
        .add_field(FieldSchema::string(fields::SECTION))
        .map_err(|e| KbError::Other(format!("zvec add section field: {e}")))?;
    schema
        .add_field(FieldSchema::string(fields::CONTEXTUAL_PREFIX))
        .map_err(|e| KbError::Other(format!("zvec add contextual_prefix field: {e}")))?;
    schema
        .add_field(FieldSchema::string(fields::EMBEDDING_MODEL))
        .map_err(|e| KbError::Other(format!("zvec add embedding_model field: {e}")))?;
    schema
        .add_field(FieldSchema::int64(fields::CHUNK_INDEX))
        .map_err(|e| KbError::Other(format!("zvec add chunk_index field: {e}")))?;
    schema
        .add_field(FieldSchema::string(fields::METADATA_JSON))
        .map_err(|e| KbError::Other(format!("zvec add metadata_json field: {e}")))?;

    let collection = zvec_bindings::create_and_open(path, schema)
        .map_err(|e| KbError::Other(format!("zvec create_and_open: {e}")))?;
    let params = IndexParams::hnsw(16, 200, MetricType::Cosine, QuantizeType::Undefined);
    collection
        .create_index(fields::VECTOR, params)
        .map_err(|e| KbError::Other(format!("zvec create_index: {e}")))?;
    Ok(collection)
}
