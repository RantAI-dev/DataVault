//! Integration test umbrella.
//!
//! Every per-module test lives under `tests/integration/<name>_test.rs` and
//! is included here so the entire suite ships in a single test binary. This
//! avoids polluting the global test target list and lets all modules share a
//! single `tests/integration/common.rs` (ENV_LOCK) for env-mutation
//! serialization.

// ENV_LOCK is a `std::sync::Mutex` held across `await` on purpose: tokio
// tests run on a current-thread runtime so the guard never migrates, and we
// need the lock to outlive the awaited HTTP/mock-server I/O. Disable the
// blanket clippy lint here instead of marking every test site.
#![allow(clippy::await_holding_lock)]
// Tests pass an owned `Vec` or single-element slice in dozens of places for
// readability; the suggested `slice::from_ref` rewrites obscure intent.
#![allow(clippy::cloned_ref_to_slice_refs)]

#[path = "integration/common.rs"]
mod common;

#[path = "integration/api_test.rs"]
mod api_test;
#[path = "integration/chunk_test.rs"]
mod chunk_test;
#[path = "integration/cli_test.rs"]
mod cli_test;
#[path = "integration/config_test.rs"]
mod config_test;
#[path = "integration/embed_test.rs"]
mod embed_test;
#[path = "integration/factory_test.rs"]
mod factory_test;
#[path = "integration/extract_test.rs"]
mod extract_test;
#[path = "integration/file_test.rs"]
mod file_test;
#[path = "integration/maintenance_test.rs"]
mod maintenance_test;
#[path = "integration/parity_helpers.rs"]
mod parity_helpers;
#[path = "integration/parity_test.rs"]
mod parity_test;
#[path = "integration/rerank_test.rs"]
mod rerank_test;
#[path = "integration/retrieve_test.rs"]
mod retrieve_test;
#[path = "integration/store_sqlite_test.rs"]
mod store_sqlite_test;

#[cfg(feature = "tantivy-backend")]
#[path = "integration/tantivy_backend_test.rs"]
mod tantivy_backend_test;

#[cfg(feature = "zvec-backend")]
#[path = "integration/zvec_backend_test.rs"]
mod zvec_backend_test;

#[cfg(feature = "lancedb-backend")]
#[path = "integration/lancedb_backend_test.rs"]
mod lancedb_backend_test;

#[cfg(feature = "cozo-backend")]
#[path = "integration/cozo_backend_test.rs"]
mod cozo_backend_test;

#[cfg(feature = "postgres-backend")]
#[path = "integration/postgres_backend_test.rs"]
mod postgres_backend_test;

#[cfg(feature = "qdrant-backend")]
#[path = "integration/qdrant_backend_test.rs"]
mod qdrant_backend_test;

#[cfg(feature = "quickwit-backend")]
#[path = "integration/quickwit_backend_test.rs"]
mod quickwit_backend_test;

#[cfg(feature = "falkordb-backend")]
#[path = "integration/falkordb_backend_test.rs"]
mod falkordb_backend_test;
