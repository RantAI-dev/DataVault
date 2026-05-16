//! Qdrant-backed [`crate::store::VectorStore`] implementation.
//!
//! Qdrant is a managed vector search engine; this backend talks to it
//! over gRPC via the `qdrant-client` crate (tonic + tokio). Logically
//! parallel to the embedded Zvec / LanceDB / sqlite-vec backends — same
//! trait, same `VectorHit` shape, but the vectors live in a Qdrant
//! collection out-of-process.
//!
//! ## Layout
//!
//! - `mod.rs` — public [`QdrantVectorStore`] type + `connect` constructor
//!   that creates the collection if missing + the `chunk_point_id`
//!   helper that maps a stable `ChunkId` string into a UUID
//!   (Qdrant only accepts UUID or u64 point ids).
//! - `store.rs` — `impl VectorStore for QdrantVectorStore` plus the
//!   payload (de)serialization helpers.
//!
//! ## Collection schema
//!
//! One Qdrant collection per `QdrantVectorStore` (caller picks the name).
//! Vector size = `cfg.embedding_dim`, distance = Cosine. The payload
//! carries the columns the orchestrator + re-embed pipeline need to
//! reconstruct a [`crate::store::VectorHit`]:
//!
//! - `document_id` — `String`, filter target for delete-by-doc and the
//!   `SearchFilter::document_ids` filter.
//! - `content` — `String`, returned in the hit.
//! - `section` — `String?`, optional chunk-local section.
//! - `contextual_prefix` — `String?`, optional retrieval-time prefix.
//! - `embedding_model` — `String?`, tag used by the re-embed pipeline.
//! - `chunk_index` — `i64`, mirrors `ChunkMetadata::chunk_index`.
//!
//! ## Point ids
//!
//! Qdrant's `PointId` only accepts UUID or `u64` — passing an opaque
//! string like `rantai_doc_alpha_3` would be interpreted as a UUID and
//! rejected. We derive a deterministic UUID v5 from the chunk_id string
//! using a fixed namespace (`UUID_NS_OID`). The mapping is one-way
//! collision-free in practice (≤ 2⁻¹²⁰ collision probability for our
//! ingest volumes), and `update_chunk_embedding` re-derives the same id
//! so re-embed walks work without an extra lookup table.

use qdrant_client::qdrant::{
    CountPointsBuilder, CreateCollectionBuilder, Distance, VectorParamsBuilder,
};
use qdrant_client::Qdrant;
use uuid::Uuid;

use crate::{ChunkId, KbError, KbResult};

mod store;

/// Fixed UUID namespace used to derive a Qdrant PointId from a chunk_id
/// string. Drawn from `Uuid::NAMESPACE_OID` so re-runs across processes
/// produce identical ids (idempotent upsert).
const POINT_ID_NAMESPACE: Uuid = Uuid::NAMESPACE_OID;

/// Map a stable ChunkId string into the UUID-v5 used as the Qdrant
/// PointId. Same input → same output across calls + processes.
pub(crate) fn chunk_point_id(chunk_id: &ChunkId) -> String {
    Uuid::new_v5(&POINT_ID_NAMESPACE, chunk_id.0.as_bytes()).to_string()
}

/// Qdrant-backed [`crate::store::VectorStore`]. Holds a [`Qdrant`]
/// client (cheap to clone — internally `Arc<Channel>`) plus the
/// collection name + expected vector dimension.
pub struct QdrantVectorStore {
    pub(crate) client: Qdrant,
    pub(crate) collection: String,
    pub(crate) dim: usize,
}

impl QdrantVectorStore {
    /// Connect to a Qdrant server and ensure the named collection exists.
    /// If the collection already exists, no schema change is made — the
    /// caller is responsible for ensuring vector size matches.
    ///
    /// **Fail-fast:** any client construction or collection-create error
    /// surfaces as [`KbError::Other`] without leaking the URL.
    pub async fn connect(url: &str, collection: &str, dim: usize) -> KbResult<Self> {
        let client = Qdrant::from_url(url)
            .build()
            .map_err(|e| KbError::Other(format!("qdrant connect: {e}")))?;
        ensure_collection(&client, collection, dim).await?;
        Ok(Self {
            client,
            collection: collection.into(),
            dim,
        })
    }
}

/// Create the collection if it doesn't already exist. Idempotent — the
/// `collection_exists` precheck means re-running against a primed Qdrant
/// is a no-op and never overwrites schema.
async fn ensure_collection(client: &Qdrant, name: &str, dim: usize) -> KbResult<()> {
    let exists = client
        .collection_exists(name)
        .await
        .map_err(|e| KbError::Other(format!("qdrant collection_exists: {e}")))?;
    if exists {
        return Ok(());
    }
    client
        .create_collection(
            CreateCollectionBuilder::new(name)
                .vectors_config(VectorParamsBuilder::new(dim as u64, Distance::Cosine)),
        )
        .await
        .map_err(|e| KbError::Other(format!("qdrant create_collection: {e}")))?;
    Ok(())
}

/// Build a `CountPointsBuilder` for the configured collection — used by
/// chunk-count helpers in `store.rs`. Kept here so the collection-name
/// borrow stays scoped to a single call site.
pub(crate) fn count_builder(collection: &str) -> CountPointsBuilder {
    CountPointsBuilder::new(collection).exact(true)
}
