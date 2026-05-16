//! Tantivy-backed [`crate::store::LexicalStore`] implementation.
//!
//! Tantivy is an embedded, pure-Rust BM25 / FTS engine — roughly the Rust
//! analogue of Lucene, but ~2x faster on indexed throughput per upstream
//! benchmarks. We use it as the fast embedded lexical path next to the
//! existing SQLite FTS5 impl; selection between the two arrives in
//! Phase 4 (runtime config).
//!
//! ## Layout
//!
//! - `mod.rs` — public [`TantivyLexicalStore`] type + `open` / `open_in_ram`
//!   constructors + cached field handles.
//! - `store.rs` — `impl LexicalStore for TantivyLexicalStore` plus the
//!   internal blocking helpers wrapped in `tokio::task::spawn_blocking`.
//!
//! ## Lifecycle
//!
//! Tantivy's `IndexWriter` is the only object allowed to mutate the index,
//! and only one writer can exist per index at a time. We keep one
//! `IndexWriter` per [`TantivyLexicalStore`] guarded by an async `Mutex` so
//! concurrent ingest calls serialize through the writer. Searches use a
//! `Reader` which is cheap to clone — every `bm25_search` acquires a
//! searcher pointing at the most recently committed snapshot.
//!
//! ## Schema
//!
//! Three fields:
//! - `id` — `STRING | STORED` (the `ChunkId` as an exact-match term + we
//!   need to read it back when ranking results).
//! - `document_id` — `STRING | STORED` (returned in [`crate::store::Bm25Hit`]
//!   so the orchestrator can join doc metadata via `MetadataStore`).
//! - `content` — `TEXT | STORED` (the indexed field; default `QueryParser`
//!   target). `STORED` because the hit type carries the chunk content for
//!   downstream rerank/RRF.
//!
//! `STRING` (not `TEXT`) for ids keeps them un-tokenized so `delete_term`
//! matches on the full id string instead of stemmed sub-tokens.

use std::path::Path;
use std::sync::Arc;

use tantivy::schema::{Field, Schema, STORED, STRING, TEXT};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy};
use tokio::sync::Mutex;

use crate::{KbError, KbResult};

mod store;

/// Cached `Field` handles. Tantivy field lookups go through the schema
/// every time, so caching the handles in the store cuts a couple hashmap
/// hits per indexed chunk.
#[derive(Clone, Copy)]
pub(crate) struct TantivyFields {
    pub(crate) id: Field,
    pub(crate) document_id: Field,
    pub(crate) content: Field,
}

/// Tantivy-backed [`crate::store::LexicalStore`].
///
/// Owns the long-lived `IndexWriter` + `IndexReader`. Constructed once
/// per process and cloned cheaply via `Arc`. Backed by either an on-disk
/// `MmapDirectory` ([`Self::open`]) or an in-memory `RamDirectory` for
/// tests ([`Self::open_in_ram`]).
pub struct TantivyLexicalStore {
    #[allow(dead_code)] // retained for debugging / future schema introspection
    index: Index,
    reader: IndexReader,
    writer: Arc<Mutex<IndexWriter>>,
    fields: TantivyFields,
}

/// Default `IndexWriter` memory budget. 50 MB matches the official
/// tantivy `basic_search` example and is plenty for our small batches.
/// Bump per-instance via `with_writer_heap` if profiling shows ingest
/// throughput bottlenecked on segment merges.
const DEFAULT_WRITER_HEAP_BYTES: usize = 50_000_000;

impl TantivyLexicalStore {
    /// Open (or create) a Tantivy index at `path`. Creates the directory
    /// if missing. The on-disk format is forward-compatible across
    /// tantivy patch versions but NOT across minor versions — see
    /// `Index::open_in_dir` docs.
    pub async fn open(path: impl AsRef<Path>) -> KbResult<Self> {
        let path = path.as_ref().to_path_buf();
        tokio::fs::create_dir_all(&path).await?;
        tokio::task::spawn_blocking(move || -> KbResult<Self> {
            let schema = build_schema();
            let fields = resolve_fields(&schema);
            let index = Index::open_or_create(
                tantivy::directory::MmapDirectory::open(&path)
                    .map_err(|e| KbError::Other(format!("tantivy open dir: {e}")))?,
                schema,
            )
            .map_err(|e| KbError::Other(format!("tantivy open_or_create: {e}")))?;
            Self::from_index(index, fields)
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }

    /// Open an in-memory Tantivy index. For tests / ephemeral pipelines
    /// where persistence is unwanted. Uses `RamDirectory` under the hood.
    pub fn open_in_ram() -> KbResult<Self> {
        let schema = build_schema();
        let fields = resolve_fields(&schema);
        let index = Index::create_in_ram(schema);
        Self::from_index(index, fields)
    }

    fn from_index(index: Index, fields: TantivyFields) -> KbResult<Self> {
        let writer: IndexWriter = index
            .writer(DEFAULT_WRITER_HEAP_BYTES)
            .map_err(|e| KbError::Other(format!("tantivy writer: {e}")))?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::OnCommitWithDelay)
            .try_into()
            .map_err(|e| KbError::Other(format!("tantivy reader: {e}")))?;
        Ok(Self {
            index,
            reader,
            writer: Arc::new(Mutex::new(writer)),
            fields,
        })
    }
}

/// Build the schema used by every `TantivyLexicalStore`. Kept private so
/// callers can't accidentally pass a mismatched schema to
/// [`TantivyLexicalStore::from_index`].
fn build_schema() -> Schema {
    let mut builder = Schema::builder();
    builder.add_text_field("id", STRING | STORED);
    builder.add_text_field("document_id", STRING | STORED);
    builder.add_text_field("content", TEXT | STORED);
    builder.build()
}

fn resolve_fields(schema: &Schema) -> TantivyFields {
    // `get_field` returns `Result<Field, _>` only because the field might
    // not exist; we built the schema ourselves four lines up so every
    // unwrap here is genuinely infallible.
    TantivyFields {
        id: schema.get_field("id").expect("schema defines id"),
        document_id: schema
            .get_field("document_id")
            .expect("schema defines document_id"),
        content: schema.get_field("content").expect("schema defines content"),
    }
}
