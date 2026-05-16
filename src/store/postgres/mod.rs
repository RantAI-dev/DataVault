//! PostgreSQL-backed [`crate::store::MetadataStore`] implementation.
//!
//! Parallel to [`super::sqlite::SqliteStore`]'s metadata role — same trait,
//! same semantics (soft-delete with `deleted_at`, retrieval-stats, batch
//! get-by-id), but talking to a Postgres server over the wire via the
//! `sqlx` crate (driver split: `sqlx-core` + `sqlx-postgres` to dodge a
//! `libsqlite3-sys` links collision with rusqlite — see the prep commit's
//! Cargo.toml notes).
//!
//! ## Layout
//!
//! - `mod.rs` — public [`PgMetadataStore`] type + connect / from-pool
//!   constructors + the small `From<sqlx_core::Error>` shim that lets
//!   sqlx errors propagate through `KbResult` without bloating
//!   [`crate::KbError`] for non-postgres callers.
//! - `schema.rs` — idempotent `CREATE TABLE IF NOT EXISTS` migration
//!   covering the same logical schema as the SQLite store but with
//!   idiomatic Postgres types (`TEXT[]`, `JSONB`, `TIMESTAMPTZ`).
//! - `store.rs` — `impl MetadataStore for PgMetadataStore`.
//!
//! ## Why a parallel impl?
//!
//! The SqliteStore JSON-encodes `categories` + `metadata` into TEXT
//! columns because SQLite has no array / native JSON type that's
//! ergonomic across rusqlite. Postgres has both, so this backend stores
//! them as `TEXT[]` and `JSONB` directly — the trait is unchanged but the
//! storage shape gets a free ergonomics + query-time win (e.g. future
//! category filters can `WHERE 'FAQ' = ANY(categories)` instead of LIKE-
//! pattern-matching a JSON string).
//!
//! ## Connect / fail-fast
//!
//! [`PgMetadataStore::connect`] runs the migration on success — if the
//! caller hands us a URL that talks but lacks DDL permission, we fail
//! early rather than letting the first `create_document` blow up. The
//! returned [`crate::KbError::Other`] message never contains the
//! connection URL (which may carry a password) — only the underlying
//! sqlx error's `Display`, which sqlx already redacts.

use sqlx_core::error::Error as SqlxError;
use sqlx_postgres::{PgPool, PgPoolOptions};

use crate::{KbError, KbResult};

pub(crate) mod schema;
mod store;

/// Convert a `sqlx-core` error into a [`KbError::Other`] without leaking
/// the connection string. sqlx's `Display` impls already redact secrets
/// from the message body, so this is a thin wrap.
pub(crate) fn map_sqlx(err: SqlxError) -> KbError {
    KbError::Other(format!("postgres: {err}"))
}

/// Postgres-backed [`crate::store::MetadataStore`]. Holds a [`PgPool`]
/// (which is internally `Clone` + `Arc`-y) so cloning the store is cheap
/// and the pool's connections are shared across handles.
pub struct PgMetadataStore {
    pub(crate) pool: PgPool,
}

impl PgMetadataStore {
    /// Connect to a Postgres server and run the schema migration. Pool
    /// is built with conservative defaults (max 5 connections); call
    /// [`Self::from_pool`] to bring your own.
    ///
    /// **No connection string is ever logged.** Errors bubble through
    /// [`map_sqlx`] which only carries sqlx's already-redacted message.
    pub async fn connect(url: &str) -> KbResult<Self> {
        let pool = PgPoolOptions::new()
            .max_connections(5)
            .connect(url)
            .await
            .map_err(map_sqlx)?;
        schema::migrate(&pool).await?;
        Ok(Self { pool })
    }

    /// Build a `PgMetadataStore` over an existing pool. Useful when the
    /// host already owns a `PgPool` (e.g. multiplexing the same pool for
    /// non-datavault tables) or when configuring custom pool options.
    /// Still runs the migration so the schema is present on first use.
    pub async fn from_pool(pool: PgPool) -> KbResult<Self> {
        schema::migrate(&pool).await?;
        Ok(Self { pool })
    }
}
