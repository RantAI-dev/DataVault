//! DataVault — embedded knowledge base for RAG applications.
//!
//! A self-contained Rust crate that ports the `rantaiclaw` KB subsystem
//! into a reusable library + two binaries:
//!
//! - **library** — `datavault::*` for embedding the KB in another Rust app.
//! - **`datavault` CLI** — agent-shellable command-line surface with TOON
//!   output.
//! - **`datavault-server` HTTP** — axum-based JSON router for web/scripted
//!   callers.
//!
//! Storage uses `sqlite-vec` for ANN + FTS5 for BM25 (hybrid retrieval).
//! Embeddings default to OpenRouter; rerankers, MinerU, and vision-LLM
//! extractors are pluggable behind trait objects.

pub mod api;
pub mod chunk;
pub mod cli;
pub mod config;
pub mod embed;
pub mod error;
pub mod extract;
pub mod file;
pub mod maintenance;
pub mod rerank;
pub mod retrieve;
pub mod store;
pub mod types;

pub use config::KbConfig;
pub use error::{KbError, KbResult};
pub use store::build_data_layer;
pub use types::{
    Chunk, ChunkId, ChunkMetadata, Document, DocumentId, Entity, EntityId, SearchResult,
};
