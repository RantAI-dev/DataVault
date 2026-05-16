//! `MetadataStore` trait impl for [`super::PgMetadataStore`].
//!
//! Every method maps to a single SQL statement (or a small static set —
//! see `delete_document`). We deliberately use `sqlx::query` / `query_as`
//! (runtime-checked) rather than `sqlx::query!` (compile-time) because
//! the macro variants need a live DATABASE_URL during `cargo build` —
//! infeasible in CI without docker-up. Runtime-checked queries are
//! still parameterized, so SQL injection is not a concern.
//!
//! Parity notes vs the SQLite impl:
//! - `categories` is a real `TEXT[]` column here (`Vec<String>` round-
//!   trips natively via sqlx); SQLite JSON-encoded it.
//! - `metadata` is `JSONB`; sqlx's `Json<T>` wrapper carries the value.
//! - timestamps are `TIMESTAMPTZ` and round-trip through `chrono::DateTime
//!   <Utc>` directly — no string parsing.
//! - soft delete = `UPDATE document SET deleted_at = NOW()`. Hard delete
//!   = `DELETE FROM document WHERE id = $1`.
//! - `get_documents_batch` uses `WHERE id = ANY($1::text[])` so we get a
//!   single round-trip + planner-friendly indexable filter without
//!   building dynamic placeholders.

use std::collections::HashMap;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use sqlx_core::row::Row;
use sqlx_core::types::Json;
use sqlx_postgres::{PgRow, Postgres};

use super::{map_sqlx, PgMetadataStore};
use crate::store::MetadataStore;
use crate::{Document, DocumentId, KbError, KbResult};

/// Map a single `PgRow` to a [`Document`]. Kept at module scope so both
/// the single-row and batch read paths share the projection.
fn map_row(row: PgRow) -> KbResult<Document> {
    let id: String = row.try_get("id").map_err(map_sqlx)?;
    let title: String = row.try_get("title").map_err(map_sqlx)?;
    let content: String = row.try_get("content").map_err(map_sqlx)?;
    let categories: Vec<String> = row.try_get("categories").map_err(map_sqlx)?;
    let subcategory: Option<String> = row.try_get("subcategory").map_err(map_sqlx)?;
    let metadata: Json<serde_json::Value> = row.try_get("metadata").map_err(map_sqlx)?;
    let s3_key: Option<String> = row.try_get("s3_key").map_err(map_sqlx)?;
    let file_type: Option<String> = row.try_get("file_type").map_err(map_sqlx)?;
    let mime_type: Option<String> = row.try_get("mime_type").map_err(map_sqlx)?;
    let file_size: Option<i64> = row.try_get("file_size").map_err(map_sqlx)?;
    let organization_id: Option<String> = row.try_get("organization_id").map_err(map_sqlx)?;
    let created_by: Option<String> = row.try_get("created_by").map_err(map_sqlx)?;
    let session_id: Option<String> = row.try_get("session_id").map_err(map_sqlx)?;
    let artifact_type: Option<String> = row.try_get("artifact_type").map_err(map_sqlx)?;
    let created_at: DateTime<Utc> = row.try_get("created_at").map_err(map_sqlx)?;
    let updated_at: DateTime<Utc> = row.try_get("updated_at").map_err(map_sqlx)?;
    let deleted_at: Option<DateTime<Utc>> = row.try_get("deleted_at").map_err(map_sqlx)?;
    let retention_days: Option<i32> = row.try_get("retention_days").map_err(map_sqlx)?;
    let retrieval_count: i64 = row.try_get("retrieval_count").map_err(map_sqlx)?;
    let last_retrieved_at: Option<DateTime<Utc>> =
        row.try_get("last_retrieved_at").map_err(map_sqlx)?;

    Ok(Document {
        id: DocumentId(id),
        title,
        content,
        categories,
        subcategory,
        metadata: metadata.0,
        s3_key,
        file_type,
        mime_type,
        #[allow(clippy::cast_sign_loss)]
        file_size: file_size.map(|v| v as u64),
        organization_id,
        created_by,
        session_id,
        artifact_type,
        created_at,
        updated_at,
        deleted_at,
        retention_days,
        retrieval_count,
        last_retrieved_at,
    })
}

#[async_trait]
impl MetadataStore for PgMetadataStore {
    async fn create_document(&self, doc: &Document) -> KbResult<()> {
        sqlx_core::query::query::<Postgres>(
            r#"INSERT INTO document (
                id, title, content, categories, subcategory, metadata,
                s3_key, file_type, mime_type, file_size,
                organization_id, created_by, session_id, artifact_type,
                created_at, updated_at, deleted_at, retention_days,
                retrieval_count, last_retrieved_at
            ) VALUES (
                $1, $2, $3, $4, $5, $6,
                $7, $8, $9, $10,
                $11, $12, $13, $14,
                $15, $16, $17, $18,
                $19, $20
            )"#,
        )
        .bind(&doc.id.0)
        .bind(&doc.title)
        .bind(&doc.content)
        .bind(&doc.categories)
        .bind(&doc.subcategory)
        .bind(Json(&doc.metadata))
        .bind(&doc.s3_key)
        .bind(&doc.file_type)
        .bind(&doc.mime_type)
        .bind(doc.file_size.map(|v| v as i64))
        .bind(&doc.organization_id)
        .bind(&doc.created_by)
        .bind(&doc.session_id)
        .bind(&doc.artifact_type)
        .bind(doc.created_at)
        .bind(doc.updated_at)
        .bind(doc.deleted_at)
        .bind(doc.retention_days)
        .bind(doc.retrieval_count)
        .bind(doc.last_retrieved_at)
        .execute(&self.pool)
        .await
        .map_err(map_sqlx)?;
        Ok(())
    }

    async fn get_document(&self, id: &DocumentId) -> KbResult<Option<Document>> {
        let row = sqlx_core::query::query::<Postgres>(
            "SELECT * FROM document WHERE id = $1 AND deleted_at IS NULL",
        )
        .bind(&id.0)
        .fetch_optional(&self.pool)
        .await
        .map_err(map_sqlx)?;
        row.map(map_row).transpose()
    }

    async fn update_document(&self, doc: &Document) -> KbResult<()> {
        let result = sqlx_core::query::query::<Postgres>(
            r#"UPDATE document SET
                title = $1, content = $2, categories = $3, subcategory = $4,
                metadata = $5, s3_key = $6, file_type = $7, mime_type = $8,
                file_size = $9, organization_id = $10, created_by = $11,
                session_id = $12, artifact_type = $13, updated_at = $14,
                deleted_at = $15, retention_days = $16,
                retrieval_count = $17, last_retrieved_at = $18
            WHERE id = $19"#,
        )
        .bind(&doc.title)
        .bind(&doc.content)
        .bind(&doc.categories)
        .bind(&doc.subcategory)
        .bind(Json(&doc.metadata))
        .bind(&doc.s3_key)
        .bind(&doc.file_type)
        .bind(&doc.mime_type)
        .bind(doc.file_size.map(|v| v as i64))
        .bind(&doc.organization_id)
        .bind(&doc.created_by)
        .bind(&doc.session_id)
        .bind(&doc.artifact_type)
        .bind(doc.updated_at)
        .bind(doc.deleted_at)
        .bind(doc.retention_days)
        .bind(doc.retrieval_count)
        .bind(doc.last_retrieved_at)
        .bind(&doc.id.0)
        .execute(&self.pool)
        .await
        .map_err(map_sqlx)?;
        if result.rows_affected() == 0 {
            return Err(KbError::NotFound(format!("document {}", doc.id.0)));
        }
        Ok(())
    }

    async fn delete_document(&self, id: &DocumentId, soft: bool) -> KbResult<()> {
        if soft {
            sqlx_core::query::query::<Postgres>(
                "UPDATE document SET deleted_at = NOW(), updated_at = NOW() WHERE id = $1",
            )
            .bind(&id.0)
            .execute(&self.pool)
            .await
            .map_err(map_sqlx)?;
        } else {
            sqlx_core::query::query::<Postgres>("DELETE FROM document WHERE id = $1")
                .bind(&id.0)
                .execute(&self.pool)
                .await
                .map_err(map_sqlx)?;
        }
        Ok(())
    }

    async fn list_documents(&self, organization_id: Option<&str>) -> KbResult<Vec<Document>> {
        let rows = if let Some(org) = organization_id {
            sqlx_core::query::query::<Postgres>(
                "SELECT * FROM document
                 WHERE organization_id = $1 AND deleted_at IS NULL
                 ORDER BY created_at DESC",
            )
            .bind(org)
            .fetch_all(&self.pool)
            .await
        } else {
            sqlx_core::query::query::<Postgres>(
                "SELECT * FROM document
                 WHERE deleted_at IS NULL
                 ORDER BY created_at DESC",
            )
            .fetch_all(&self.pool)
            .await
        }
        .map_err(map_sqlx)?;

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(map_row(row)?);
        }
        Ok(out)
    }

    async fn record_retrieval_hits(&self, ids: &[DocumentId]) -> KbResult<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let id_strings: Vec<String> = ids.iter().map(|d| d.0.clone()).collect();
        sqlx_core::query::query::<Postgres>(
            "UPDATE document
             SET retrieval_count = retrieval_count + 1,
                 last_retrieved_at = NOW()
             WHERE id = ANY($1::text[])",
        )
        .bind(&id_strings)
        .execute(&self.pool)
        .await
        .map_err(map_sqlx)?;
        Ok(())
    }

    async fn get_documents_batch(&self, ids: &[DocumentId]) -> KbResult<Vec<Document>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let id_strings: Vec<String> = ids.iter().map(|d| d.0.clone()).collect();
        let rows = sqlx_core::query::query::<Postgres>(
            "SELECT * FROM document
             WHERE id = ANY($1::text[]) AND deleted_at IS NULL",
        )
        .bind(&id_strings)
        .fetch_all(&self.pool)
        .await
        .map_err(map_sqlx)?;

        let mut out: HashMap<String, Document> = HashMap::with_capacity(rows.len());
        for row in rows {
            let doc = map_row(row)?;
            out.insert(doc.id.0.clone(), doc);
        }
        // Preserve the caller's id order — same contract as the SQLite
        // batch impl ("return docs that exist, drop missing ones").
        Ok(ids
            .iter()
            .filter_map(|id| out.remove(&id.0))
            .collect())
    }
}
