//! Idempotent Postgres schema migration for [`super::PgMetadataStore`].
//!
//! Every statement is `CREATE ... IF NOT EXISTS` so calling [`migrate`]
//! on an already-initialized DB is a no-op. The schema mirrors the
//! SQLite store's logical shape (one `document` row per source doc) but
//! switches to idiomatic Postgres types — `TEXT[]` for categories,
//! `JSONB` for metadata, `TIMESTAMPTZ` for time columns.
//!
//! ## Tables
//!
//! - `document` — full per-doc record. Primary key `id` (TEXT, same
//!   shape as [`crate::DocumentId`]). Soft-delete via `deleted_at`;
//!   retrieval-analytics via `retrieval_count` + `last_retrieved_at`.
//! - `knowledge_base_group` — grouping label for cross-doc collections.
//! - `document_group` — join table (composite PK + FK cascades).
//! - `category` — workspace categories; unique on `(organization_id,
//!   name)` so the same name can repeat across orgs.
//!
//! v0.2 only exercises `document` directly — the other three are part
//! of the schema so a Phase 4 migration job can backfill an existing
//! Postgres dump without recreating tables.

use sqlx_postgres::PgPool;

use super::map_sqlx;
use crate::KbResult;

const MIGRATIONS: &[&str] = &[
    r#"CREATE TABLE IF NOT EXISTS document (
        id              TEXT PRIMARY KEY,
        title           TEXT NOT NULL,
        content         TEXT NOT NULL,
        categories      TEXT[] NOT NULL DEFAULT '{}',
        subcategory     TEXT,
        metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
        s3_key          TEXT,
        file_type       TEXT,
        mime_type       TEXT,
        file_size       BIGINT,
        organization_id TEXT,
        created_by      TEXT,
        session_id      TEXT,
        artifact_type   TEXT,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        deleted_at      TIMESTAMPTZ,
        retention_days  INTEGER,
        retrieval_count BIGINT NOT NULL DEFAULT 0,
        last_retrieved_at TIMESTAMPTZ
    )"#,
    "CREATE INDEX IF NOT EXISTS document_org_idx ON document(organization_id)",
    "CREATE INDEX IF NOT EXISTS document_deleted_idx ON document(deleted_at)",
    r#"CREATE TABLE IF NOT EXISTS knowledge_base_group (
        id              TEXT PRIMARY KEY,
        name            TEXT NOT NULL,
        description     TEXT,
        color           TEXT,
        organization_id TEXT,
        created_by      TEXT,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )"#,
    r#"CREATE TABLE IF NOT EXISTS document_group (
        document_id TEXT NOT NULL REFERENCES document(id) ON DELETE CASCADE,
        group_id    TEXT NOT NULL REFERENCES knowledge_base_group(id) ON DELETE CASCADE,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (document_id, group_id)
    )"#,
    "CREATE INDEX IF NOT EXISTS document_group_group_idx ON document_group(group_id)",
    r#"CREATE TABLE IF NOT EXISTS category (
        id              TEXT PRIMARY KEY,
        name            TEXT NOT NULL,
        label           TEXT NOT NULL,
        color           TEXT NOT NULL,
        is_system       BOOLEAN NOT NULL DEFAULT FALSE,
        organization_id TEXT,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        UNIQUE (organization_id, name)
    )"#,
];

/// Apply every migration. Idempotent — each statement is `IF NOT EXISTS`
/// so re-running on a primed DB is a no-op. Run sequentially because
/// some statements reference tables created by earlier statements (the
/// FK in `document_group`).
pub async fn migrate(pool: &PgPool) -> KbResult<()> {
    for stmt in MIGRATIONS {
        sqlx_core::raw_sql::raw_sql(stmt)
            .execute(pool)
            .await
            .map_err(map_sqlx)?;
    }
    Ok(())
}
