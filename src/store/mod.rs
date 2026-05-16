//! Storage backends for the Knowledge Base.
//!
//! v0.2 splits storage into four narrower traits — [`MetadataStore`],
//! [`VectorStore`], [`LexicalStore`], and the future-facing [`GraphStore`]
//! — so multiple backends can be mixed per layer (e.g. SQLite metadata +
//! Zvec vectors + Tantivy lexical + Cozo graph). A backend may implement
//! any subset; the bundled [`sqlite::SqliteStore`] today implements the
//! three mandatory traits and is composed into a [`DataLayer`] via
//! [`DataLayer::from_single`].
//!
//! Cross-trait concern: vector + lexical search returns *hits* (chunk id +
//! doc id + score + content) WITHOUT joined document metadata; the
//! orchestrator (`retrieve/`) enriches hits via
//! [`MetadataStore::get_documents_batch`] before returning [`SearchResult`]s
//! to callers. This keeps each trait's surface honest about which backend
//! owns which data.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;

use crate::{Chunk, ChunkId, Document, DocumentId, KbResult};

pub mod sqlite;

#[cfg(feature = "tantivy-backend")]
pub mod tantivy;

#[cfg(feature = "zvec-backend")]
pub mod zvec;

#[cfg(feature = "lancedb-backend")]
pub mod lancedb;

#[cfg(feature = "cozo-backend")]
pub mod cozo;

#[cfg(feature = "postgres-backend")]
pub mod postgres;

#[cfg(feature = "qdrant-backend")]
pub mod qdrant;

#[cfg(feature = "quickwit-backend")]
pub mod quickwit;

#[cfg(feature = "falkordb-backend")]
pub mod falkordb;

/// Filter applied to vector + hybrid searches. Mirrors the TS
/// `VectorSearchOptions` filter subset (category, group_ids, document_ids,
/// min_similarity). Default = match-all, which matches TS behavior.
#[derive(Debug, Clone, Default)]
pub struct SearchFilter {
    pub category: Option<String>,
    pub group_ids: Vec<String>,
    pub document_ids: Option<Vec<DocumentId>>,
    pub min_similarity: Option<f32>,
}

/// Lexical hit returned by BM25 search. Kept narrower than [`SearchResult`]
/// because BM25 does not produce a similarity-comparable score — callers must
/// either rerank or fuse via RRF before mixing with vector hits.
#[derive(Debug, Clone)]
pub struct Bm25Hit {
    pub id: ChunkId,
    pub document_id: DocumentId,
    pub content: String,
    pub score: f32,
}

/// Vector-search hit. Carries enough to fuse with [`Bm25Hit`] (id +
/// document id + content + similarity) plus the chunk-local section /
/// contextual prefix the vector backend stores alongside the embedding.
///
/// Document title / categories / subcategory are **not** in this struct —
/// those come from [`MetadataStore::get_documents_batch`] in the
/// orchestrator. Backends that physically join doc metadata in the same
/// query (today's SQLite case) drop those columns from the returned rows
/// to keep the trait surface honest.
#[derive(Debug, Clone)]
pub struct VectorHit {
    pub id: ChunkId,
    pub document_id: DocumentId,
    pub content: String,
    pub section: Option<String>,
    pub similarity: f32,
    pub contextual_prefix: Option<String>,
}

// ────────────────────────────────────────────────────────────────────────────
// New traits — Phase 1 of v0.2 (trait split).
// ────────────────────────────────────────────────────────────────────────────

/// Document-level metadata + retrieval analytics. Owns the `document` table
/// in the SQLite case; other backends can be a Postgres-backed catalog,
/// a key-value store, etc.
#[async_trait]
pub trait MetadataStore: Send + Sync {
    async fn create_document(&self, doc: &Document) -> KbResult<()>;
    async fn get_document(&self, id: &DocumentId) -> KbResult<Option<Document>>;
    async fn update_document(&self, doc: &Document) -> KbResult<()>;
    async fn delete_document(&self, id: &DocumentId, soft: bool) -> KbResult<()>;
    async fn list_documents(&self, organization_id: Option<&str>) -> KbResult<Vec<Document>>;
    async fn record_retrieval_hits(&self, ids: &[DocumentId]) -> KbResult<()>;

    /// Fetch every document for the given ids in a single round-trip. Used
    /// by the orchestrator to enrich [`VectorHit`] / [`Bm25Hit`] sets into
    /// full [`SearchResult`]s without N+1-ing the metadata backend.
    /// Returns whatever docs exist (missing ids are silently dropped — the
    /// caller is responsible for skipping hits whose doc disappeared).
    async fn get_documents_batch(&self, ids: &[DocumentId]) -> KbResult<Vec<Document>>;
}

/// Chunk vectors + KNN search. Owns the embedding table (vec0 in the
/// SQLite case). The `store_chunks` write also persists chunk content +
/// per-chunk metadata because today's SQLite layout keeps them in the
/// same table; a future backend that splits content into a separate
/// store would still implement this trait but might delegate the content
/// part internally.
#[async_trait]
pub trait VectorStore: Send + Sync {
    async fn store_chunks(
        &self,
        document_id: &DocumentId,
        chunks: &[Chunk],
        embeddings: &[Vec<f32>],
        embedding_model: &str,
    ) -> KbResult<()>;

    /// KNN search. Returns chunk-level hits WITHOUT joined doc metadata —
    /// see [`VectorHit`] docs. Filtering by category / group / doc-id is
    /// honored at the backend (today via a pre-resolved allow-set in
    /// SQLite); callers pass the same [`SearchFilter`] they would have to
    /// the legacy `KbStore::search_by_vector`.
    async fn search_by_vector(
        &self,
        query: &[f32],
        limit: usize,
        filter: &SearchFilter,
    ) -> KbResult<Vec<VectorHit>>;

    async fn delete_chunks_by_document(&self, document_id: &DocumentId) -> KbResult<()>;
    async fn chunk_count(&self, document_id: &DocumentId) -> KbResult<usize>;
    async fn chunk_counts(&self, ids: &[DocumentId]) -> KbResult<HashMap<DocumentId, usize>>;
    async fn count_by_embedding_model(&self) -> KbResult<Vec<(Option<String>, usize)>>;

    /// Paginated walk over chunks for re-embedding. See the historic
    /// `KbStore::list_chunks_for_re_embed` for cursor / `skip_model`
    /// semantics — unchanged.
    async fn list_chunks_for_re_embed(
        &self,
        batch_size: usize,
        after_id: Option<&str>,
        skip_model: Option<&str>,
    ) -> KbResult<Vec<(ChunkId, String, Option<String>)>>;

    async fn update_chunk_embedding(
        &self,
        chunk_id: &ChunkId,
        new_embedding: &[f32],
        new_model: &str,
    ) -> KbResult<()>;
}

/// BM25 / FTS lexical search. Decoupled from [`VectorStore`] so a backend
/// can pair a dense-only vector store (e.g. Qdrant) with a separate
/// lexical engine (e.g. Tantivy) without forcing them through one trait.
///
/// **Write lifecycle.** Some lexical backends (SQLite FTS5) maintain their
/// index transparently via triggers fired off the underlying vector/chunk
/// table — those backends implement [`Self::index_chunk`] /
/// [`Self::unindex_chunk`] / [`Self::commit`] as no-ops. Other backends
/// (Tantivy, MeiliSearch) own their own index and need explicit writes
/// from the orchestrator: every chunk persisted via
/// [`VectorStore::store_chunks`] must be mirrored into the lexical index,
/// and every deletion via [`VectorStore::delete_chunks_by_document`] must
/// be mirrored into [`Self::unindex_chunk`]. The ingest path in
/// `cli::commands::cmd_ingest` and `api::router::ingest` calls
/// `index_chunk` per chunk and then `commit` once at the end of the batch.
#[async_trait]
pub trait LexicalStore: Send + Sync {
    async fn bm25_search(&self, query: &str, limit: usize) -> KbResult<Vec<Bm25Hit>>;

    /// Index a chunk for lexical search. For backends that hook into the
    /// vector write path (SQLite FTS5 triggers), this is a no-op. For
    /// backends owning a separate index (Tantivy), this enqueues a write —
    /// the chunk only becomes searchable after [`Self::commit`] returns.
    async fn index_chunk(
        &self,
        chunk_id: &ChunkId,
        document_id: &DocumentId,
        content: &str,
    ) -> KbResult<()>;

    /// Remove a chunk's lexical entry. No-op for trigger-driven backends.
    async fn unindex_chunk(&self, chunk_id: &ChunkId) -> KbResult<()>;

    /// Flush pending lexical writes to disk and refresh readers so newly
    /// indexed chunks are visible to [`Self::bm25_search`]. Cheap (often a
    /// `Ok(())`) for trigger-driven backends; meaningful for Tantivy.
    async fn commit(&self) -> KbResult<()>;
}

/// Optional graph backend. v0.2 defines the trait but ships no impl — the
/// SqliteStore intentionally does not implement [`GraphStore`]. Real
/// backends (Cozo, FalkorDB) arrive in v0.3.
#[async_trait]
pub trait GraphStore: Send + Sync {
    /// Upsert an entity node.
    async fn upsert_entity(&self, entity: &crate::types::Entity) -> KbResult<()>;

    /// Upsert a directed edge between two entities.
    async fn upsert_relation(
        &self,
        from: &crate::types::EntityId,
        to: &crate::types::EntityId,
        rel_type: &str,
    ) -> KbResult<()>;

    /// Find entities within `max_hops` of the given entity.
    async fn neighbors(
        &self,
        entity: &crate::types::EntityId,
        max_hops: u8,
    ) -> KbResult<Vec<crate::types::Entity>>;

    /// Drop all entities + relations.
    async fn clear(&self) -> KbResult<()>;
}

// ────────────────────────────────────────────────────────────────────────────
// DataLayer composite — one impl per trait, wired together by the host.
// ────────────────────────────────────────────────────────────────────────────

/// Composite data layer — one backend impl per trait. Same backend may
/// implement multiple traits (e.g. [`sqlite::SqliteStore`] implements
/// `MetadataStore + VectorStore + LexicalStore`) and can be wired in via
/// [`DataLayer::from_single`]. The [`GraphStore`] slot is `Option` so the
/// common no-graph deployment stays zero-cost.
#[derive(Clone)]
pub struct DataLayer {
    pub metadata: Arc<dyn MetadataStore>,
    pub vector: Arc<dyn VectorStore>,
    pub lexical: Arc<dyn LexicalStore>,
    pub graph: Option<Arc<dyn GraphStore>>,
}

impl DataLayer {
    /// Build a `DataLayer` where one backend implements all three mandatory
    /// traits (the common SqliteStore case). Relies on `Arc<S>` coercing to
    /// `Arc<dyn Trait>` via the underlying impls.
    pub fn from_single<S>(store: Arc<S>) -> Self
    where
        S: MetadataStore + VectorStore + LexicalStore + 'static,
    {
        Self {
            metadata: store.clone(),
            vector: store.clone(),
            lexical: store,
            graph: None,
        }
    }

    /// Attach a graph backend. Builder-style so callers can wire the
    /// optional layer without juggling intermediate `Option`s.
    #[must_use]
    pub fn with_graph(mut self, graph: Arc<dyn GraphStore>) -> Self {
        self.graph = Some(graph);
        self
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Backend selection enums — Phase 4 of v0.2 (runtime backend selection).
//
// Each variant names an impl that may or may not be compiled in via its
// feature flag. The factory in `factory.rs` checks `cfg(feature = "...")`
// and surfaces a `KbError::Config` at runtime if a selected backend wasn't
// compiled in. Parsing from env via `FromStr` is lenient on case and
// accepts a small set of synonyms so operators don't have to remember the
// exact spelling.
// ────────────────────────────────────────────────────────────────────────────

/// Selects the [`MetadataStore`] implementation used by [`DataLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetadataBackend {
    Sqlite,
    Postgres,
}

impl Default for MetadataBackend {
    fn default() -> Self {
        Self::Sqlite
    }
}

impl std::str::FromStr for MetadataBackend {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "sqlite" | "" => Ok(Self::Sqlite),
            "postgres" | "postgresql" | "pg" => Ok(Self::Postgres),
            other => Err(format!("unknown metadata backend: {other:?}")),
        }
    }
}

/// Selects the [`VectorStore`] implementation used by [`DataLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorBackend {
    Sqlite,
    Zvec,
    LanceDb,
    Qdrant,
}

impl Default for VectorBackend {
    fn default() -> Self {
        Self::Sqlite
    }
}

impl std::str::FromStr for VectorBackend {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "sqlite" | "" => Ok(Self::Sqlite),
            "zvec" => Ok(Self::Zvec),
            "lancedb" | "lance" => Ok(Self::LanceDb),
            "qdrant" => Ok(Self::Qdrant),
            other => Err(format!("unknown vector backend: {other:?}")),
        }
    }
}

/// Selects the [`LexicalStore`] implementation used by [`DataLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LexicalBackend {
    Sqlite,
    Tantivy,
    Quickwit,
}

impl Default for LexicalBackend {
    fn default() -> Self {
        Self::Sqlite
    }
}

impl std::str::FromStr for LexicalBackend {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "sqlite" | "" => Ok(Self::Sqlite),
            "tantivy" => Ok(Self::Tantivy),
            "quickwit" => Ok(Self::Quickwit),
            other => Err(format!("unknown lexical backend: {other:?}")),
        }
    }
}

/// Selects the optional [`GraphStore`] implementation used by [`DataLayer`].
///
/// `None` is the default — the graph slot stays empty unless an operator
/// opts in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphBackend {
    None,
    Cozo,
    FalkorDb,
}

impl Default for GraphBackend {
    fn default() -> Self {
        Self::None
    }
}

impl std::str::FromStr for GraphBackend {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "" => Ok(Self::None),
            "cozo" => Ok(Self::Cozo),
            "falkordb" | "falkor" => Ok(Self::FalkorDb),
            other => Err(format!("unknown graph backend: {other:?}")),
        }
    }
}
