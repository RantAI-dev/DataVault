//! LanceDB-backed [`crate::store::VectorStore`] implementation.
//!
//! LanceDB is a serverless, columnar vector database built on the Lance
//! file format and Apache DataFusion. Pure-Rust embedded vector store
//! with no native build deps (no cmake / C++ toolchain). Positioned as
//! the opt-in scale-up path for embedded corpora that have outgrown the
//! default `sqlite-vec` linear scan (~50k chunks per file). IVF-PQ
//! indexing scales to millions of vectors per table.
//!
//! ## Layout
//!
//! - `mod.rs` — public [`LanceDbVectorStore`] type + constructor +
//!   shared column / table name constants.
//! - `store.rs` — `impl VectorStore for LanceDbVectorStore`, all async.
//!
//! ## Storage shape
//!
//! A single Lance table (`chunks`) holds one row per chunk. The schema:
//!
//! | Column              | Arrow type                                   | Notes                                  |
//! |---------------------|----------------------------------------------|----------------------------------------|
//! | `id`                | `Utf8` (NOT NULL)                            | chunk id; PK for `merge_insert` upsert |
//! | `document_id`       | `Utf8` (NOT NULL)                            | filter target + delete-by-doc          |
//! | `content`           | `Utf8` (NOT NULL)                            | returned in [`crate::store::VectorHit`] |
//! | `chunk_index`       | `Int64` (NOT NULL)                           | mirrors `ChunkMetadata::chunk_index`   |
//! | `embedding`         | `FixedSizeList<Float32, dim>` (NOT NULL)     | the vector column                      |
//! | `section`           | `Utf8` (nullable)                            | empty string → None on read            |
//! | `contextual_prefix` | `Utf8` (nullable)                            | empty string → None on read            |
//! | `embedding_model`   | `Utf8` (nullable)                            | tag used by re-embed pipeline          |
//! | `metadata_json`     | `Utf8` (NOT NULL)                            | full serialized [`crate::types::ChunkMetadata`] |
//!
//! No ANN index is created at table open — for small corpora LanceDB's
//! brute-force scan over a `FixedSizeList<Float32>` column is fast
//! enough, and auto-indexing thousands of chunks before they exist is
//! wasted work. A future Phase 4 refinement may call `create_index`
//! once a corpus crosses ~10k chunks.
//!
//! ## Build requirements
//!
//! None beyond the crate's normal Rust toolchain. LanceDB and its
//! transitive deps (Arrow 58, DataFusion 53, lance 6) are pure-Rust.
//! The cost is build time + ~50MB of compiled output; users opt in via
//! `--features lancedb-backend`.

use std::path::Path;
use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema, SchemaRef};
use lancedb::{Connection, Table};

use crate::{KbError, KbResult};

mod store;

/// Lance table name + Arrow column names. Centralized so the impl can
/// rename them in one place if the schema ever changes; tests pull
/// through this constant block instead of hard-coding strings.
pub(crate) mod cols {
    pub const TABLE: &str = "chunks";
    pub const ID: &str = "id";
    pub const DOCUMENT_ID: &str = "document_id";
    pub const CONTENT: &str = "content";
    pub const CHUNK_INDEX: &str = "chunk_index";
    pub const EMBEDDING: &str = "embedding";
    pub const SECTION: &str = "section";
    pub const CONTEXTUAL_PREFIX: &str = "contextual_prefix";
    pub const EMBEDDING_MODEL: &str = "embedding_model";
    pub const METADATA_JSON: &str = "metadata_json";
}

/// LanceDB-backed [`crate::store::VectorStore`]. Holds an open
/// [`lancedb::Connection`] on the struct — LanceDB connections are
/// async-native and internally thread-safe (`Send + Sync`), so we don't
/// reopen per call and don't wrap in an extra lock.
pub struct LanceDbVectorStore {
    pub(crate) conn: Connection,
    /// Cached table name (today always [`cols::TABLE`], but kept as a
    /// field so a future Phase 4 multi-tenant impl can swap per-tenant
    /// tables without touching the trait surface).
    pub(crate) table_name: String,
    /// Embedding dimension recorded at open time. Used to fail fast on
    /// dim mismatches before reaching the LanceDB write path, matching
    /// the `KbError::DimensionMismatch` contract the SQLite impl provides.
    pub(crate) dim: usize,
}

impl LanceDbVectorStore {
    /// Open or create a LanceDB store at `path` with embedding dimension
    /// `dim`. If the directory already contains a Lance database the
    /// existing tables are reused; if the `chunks` table is missing it
    /// is created with the schema documented on the module. Re-opening
    /// a path that already holds a different-dim table is not validated
    /// here — the first dim-divergent insert will be rejected by the
    /// pre-flight check in `store_chunks`.
    pub async fn open(path: impl AsRef<Path>, dim: usize) -> KbResult<Self> {
        if dim == 0 {
            return Err(KbError::Config("lancedb embedding_dim must be > 0".into()));
        }
        let path = path.as_ref().to_path_buf();
        tokio::fs::create_dir_all(&path).await?;

        let uri = path
            .to_str()
            .ok_or_else(|| KbError::Config("lancedb path is not valid utf-8".into()))?
            .to_string();
        let conn = lancedb::connect(&uri)
            .execute()
            .await
            .map_err(|e| KbError::Other(format!("lancedb connect: {e}")))?;

        // Ensure the `chunks` table exists. `table_names` is cheap (lists
        // top-level entries); if missing we declare an empty table with
        // the right schema. We don't touch existing tables — re-opening
        // a populated store is non-destructive.
        let names = conn
            .table_names()
            .execute()
            .await
            .map_err(|e| KbError::Other(format!("lancedb table_names: {e}")))?;
        if !names.iter().any(|n| n == cols::TABLE) {
            let schema = build_schema(dim);
            conn.create_empty_table(cols::TABLE, schema)
                .execute()
                .await
                .map_err(|e| KbError::Other(format!("lancedb create_empty_table: {e}")))?;
        }

        Ok(Self {
            conn,
            table_name: cols::TABLE.to_string(),
            dim,
        })
    }

    /// Internal handle to the chunks table. Cheap — LanceDB caches
    /// dataset handles inside the [`Connection`] — so trait methods call
    /// this once per op instead of holding a table on the struct (which
    /// would require either a `Clone` impl on `Table` we can't guarantee
    /// or a lock).
    pub(crate) async fn table(&self) -> KbResult<Table> {
        self.conn
            .open_table(&self.table_name)
            .execute()
            .await
            .map_err(|e| KbError::Other(format!("lancedb open_table: {e}")))
    }
}

/// Build the Arrow schema for the `chunks` table. The embedding column
/// is a fixed-size list with `dim` Float32 elements — the canonical
/// LanceDB layout for vector search.
pub(crate) fn build_schema(dim: usize) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(cols::ID, DataType::Utf8, false),
        Field::new(cols::DOCUMENT_ID, DataType::Utf8, false),
        Field::new(cols::CONTENT, DataType::Utf8, false),
        Field::new(cols::CHUNK_INDEX, DataType::Int64, false),
        Field::new(
            cols::EMBEDDING,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        ),
        Field::new(cols::SECTION, DataType::Utf8, true),
        Field::new(cols::CONTEXTUAL_PREFIX, DataType::Utf8, true),
        Field::new(cols::EMBEDDING_MODEL, DataType::Utf8, true),
        Field::new(cols::METADATA_JSON, DataType::Utf8, false),
    ]))
}
