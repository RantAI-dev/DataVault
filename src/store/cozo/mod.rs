//! Cozo-backed [`crate::store::GraphStore`] implementation — the first
//! graph backend in datavault.
//!
//! Cozo is an embedded transactional database with a Datalog query
//! language; it is unusual among embedded DBs in supporting recursive
//! graph traversal natively, which is exactly the primitive
//! [`crate::store::GraphStore::neighbors`] needs.
//!
//! ## Layout
//!
//! - `mod.rs` — public [`CozoGraphStore`] type + constructors + schema
//!   bootstrap.
//! - `store.rs` — `impl GraphStore for CozoGraphStore` plus the small
//!   set of Datalog scripts the methods run.
//!
//! ## Storage choice (Phase 2)
//!
//! Cozo's persistent storage features (`storage-sqlite`,
//! `storage-rocksdb`, `storage-sled`) either collide with rusqlite's
//! bundled `libsqlite3` via `links = "sqlite3"`, or pull a large native
//! dep we'd rather not vendor. v0.2 therefore ships the cozo backend
//! atop the always-available `mem` engine — meaning [`Self::open`] and
//! [`Self::open_in_mem`] both produce an in-memory store today.
//! Persistent on-disk Cozo is deferred to Phase 4 alongside the runtime
//! backend selector, where we'll either patch the upstream cozo storage
//! feature gating or import/export Cozo state on open/shutdown.
//!
//! The mem-engine store is still fully usable: it supports the entire
//! [`crate::store::GraphStore`] surface (upsert entity, upsert relation,
//! neighbors with multi-hop traversal, clear). Tests rely on this
//! exclusively. Tantivy + Zvec are the v0.2 persistent fast paths;
//! graph persistence joins them in the follow-up.
//!
//! ## Schema
//!
//! Two relations:
//! - `entity` — `{id => name: String, entity_type: String, confidence:
//!   Float, document_id: String?, chunk_id: String?}`. Single primary
//!   key `id` so upserts are idempotent.
//! - `relation` — `{from: String, to: String, rel_type: String =>}`.
//!   Composite primary key (from, to, rel_type) so the same edge can
//!   carry multiple labels without colliding.
//!
//! Schema is created on first open and is idempotent (the
//! `::create` is wrapped in a `try` style via `Self::ensure_schema`).

use std::path::Path;

use cozo::{DbInstance, ScriptMutability};

use crate::{KbError, KbResult};

mod store;

/// Schema-create script. Idempotent because `:create` errors on an
/// existing relation, which we tolerate via match on the err message
/// in [`CozoGraphStore::ensure_schema`].
const SCHEMA: &str = r#"
{
    :create entity {
        id: String =>
        name: String,
        entity_type: String,
        confidence: Float,
        document_id: String,
        chunk_id: String,
    }
}
{
    :create relation {
        from: String,
        to: String,
        rel_type: String,
    }
}
"#;

/// Cozo-backed [`crate::store::GraphStore`]. Holds a [`cozo::DbInstance`]
/// (which is `Clone` and internally synchronized). Both constructors
/// produce an in-memory engine in v0.2; see module docs for the storage
/// caveat.
pub struct CozoGraphStore {
    pub(crate) db: DbInstance,
}

impl CozoGraphStore {
    /// Open a Cozo graph store at `path`. v0.2 ignores the path and
    /// returns an in-memory store — see module-level docs for why. The
    /// signature is kept so Phase 4 can swap in `Sqlite` / `RocksDB`
    /// without changing the API.
    pub fn open(_path: impl AsRef<Path>) -> KbResult<Self> {
        Self::open_in_mem()
    }

    /// Open an in-memory Cozo store. Real `mem` engine — backed by Cozo's
    /// `MemStorage`. Persistence is not yet wired in this phase.
    pub fn open_in_mem() -> KbResult<Self> {
        let db = DbInstance::new("mem", "", "")
            .map_err(|e| KbError::Other(format!("cozo open: {e}")))?;
        let store = Self { db };
        store.ensure_schema()?;
        Ok(store)
    }

    /// Best-effort schema bootstrap. The `:create` statements fail with
    /// a "relation already exists" report when the schema was already
    /// applied (e.g. when reopening a persistent store). That error is
    /// what we want to swallow; all other errors propagate.
    fn ensure_schema(&self) -> KbResult<()> {
        // Use Immutable for create scripts? No — :create mutates the
        // schema. ScriptMutability::Mutable is correct.
        match self.db.run_script(
            SCHEMA,
            std::collections::BTreeMap::new(),
            ScriptMutability::Mutable,
        ) {
            Ok(_) => Ok(()),
            Err(e) => {
                let msg = format!("{e}");
                if msg.contains("already exists") || msg.contains("already defined") {
                    Ok(())
                } else {
                    Err(KbError::Other(format!("cozo schema: {msg}")))
                }
            }
        }
    }
}
