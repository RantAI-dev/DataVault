//! `VectorStore` trait impl for [`super::LanceDbVectorStore`].
//!
//! Every method is fully async — LanceDB's Rust API is async-native, so
//! there's no `spawn_blocking` wrapping like the zvec impl needs.
//!
//! ## Implementation notes
//!
//! - **Inserts** use `Table::merge_insert(["id"]).when_matched_update_all().when_not_matched_insert_all()`
//!   so re-ingesting a chunk with the same `chunk_id` upserts cleanly
//!   (mirrors the zvec impl's `Collection::upsert` semantics).
//! - **Distance.** Vector queries declare `DistanceType::Cosine`, so the
//!   default `_distance` output column carries cosine distance. We map
//!   to similarity via `similarity = 1.0 - distance`, then drop hits
//!   below `min_similarity` if the filter sets one. This matches the
//!   contract every other [`VectorStore`] in the crate exposes.
//! - **Filters.** Document-id filters are pushed down into LanceDB's
//!   DataFusion `only_if` clause. Category / group filters are not yet
//!   wired into the vector path (Phase 4 will resolve allowed doc ids
//!   in the orchestrator and pass them via `SearchFilter::document_ids`).
//! - **String escaping.** Values interpolated into SQL filter strings
//!   are passed through [`escape_sql_literal`], a minimal `'` → `''`
//!   escaper so a chunk id like `o'reilly` doesn't break out of the
//!   quoted literal.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::types::Float32Type;
use arrow_array::{
    Array, FixedSizeListArray, Int64Array, RecordBatch, RecordBatchIterator, StringArray,
};
use async_trait::async_trait;
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use lancedb::DistanceType;

use super::{build_schema, cols, LanceDbVectorStore};
use crate::store::{SearchFilter, VectorHit, VectorStore};
use crate::{Chunk, ChunkId, DocumentId, KbError, KbResult};

#[async_trait]
impl VectorStore for LanceDbVectorStore {
    async fn store_chunks(
        &self,
        document_id: &DocumentId,
        chunks: &[Chunk],
        embeddings: &[Vec<f32>],
        embedding_model: &str,
    ) -> KbResult<()> {
        if chunks.len() != embeddings.len() {
            return Err(KbError::LengthMismatch {
                kind: "chunks vs embeddings",
                left: chunks.len(),
                right: embeddings.len(),
            });
        }
        // Up-front dimension validation — fail before touching the
        // table so a partial batch can't leave the index half-written.
        for (i, emb) in embeddings.iter().enumerate() {
            if emb.len() != self.dim {
                return Err(KbError::DimensionMismatch {
                    expected: self.dim,
                    got: emb.len(),
                    index: i,
                });
            }
        }
        if chunks.is_empty() {
            return Ok(());
        }

        let schema = build_schema(self.dim);
        let n = chunks.len();
        let mut ids = Vec::with_capacity(n);
        let mut doc_ids = Vec::with_capacity(n);
        let mut contents = Vec::with_capacity(n);
        let mut chunk_indexes = Vec::with_capacity(n);
        let mut sections: Vec<Option<String>> = Vec::with_capacity(n);
        let mut prefixes: Vec<Option<String>> = Vec::with_capacity(n);
        let mut models: Vec<Option<String>> = Vec::with_capacity(n);
        let mut metadata_jsons = Vec::with_capacity(n);
        // FixedSizeListArray::from_iter_primitive wants an iterator of
        // `Option<Iterator<Item = Option<f32>>>` items; build the
        // per-row vectors up front and feed them in below.
        let mut vec_rows: Vec<Vec<Option<f32>>> = Vec::with_capacity(n);

        for (chunk, embedding) in chunks.iter().zip(embeddings.iter()) {
            let chunk_id = format!("{}_{}", document_id.0, chunk.metadata.chunk_index);
            let metadata_json = serde_json::to_string(&chunk.metadata).map_err(KbError::from)?;
            ids.push(chunk_id);
            doc_ids.push(document_id.0.clone());
            contents.push(chunk.content.clone());
            chunk_indexes.push(chunk.metadata.chunk_index as i64);
            sections.push(chunk.metadata.section.clone());
            prefixes.push(chunk.metadata.contextual_prefix.clone());
            models.push(Some(embedding_model.to_string()));
            metadata_jsons.push(metadata_json);
            vec_rows.push(embedding.iter().copied().map(Some).collect());
        }

        let embedding_arr = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            vec_rows.into_iter().map(Some),
            self.dim as i32,
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(StringArray::from(doc_ids)),
                Arc::new(StringArray::from(contents)),
                Arc::new(Int64Array::from(chunk_indexes)),
                Arc::new(embedding_arr),
                Arc::new(StringArray::from(sections)),
                Arc::new(StringArray::from(prefixes)),
                Arc::new(StringArray::from(models)),
                Arc::new(StringArray::from(metadata_jsons)),
            ],
        )
        .map_err(|e| KbError::Other(format!("lancedb record batch: {e}")))?;

        let table = self.table().await?;
        // merge_insert keys on the chunk id PK; matched rows are
        // overwritten with the new values, missing rows are inserted.
        // That gives us idempotent re-ingest without an explicit
        // delete-then-insert pass.
        let reader: Box<dyn arrow_array::RecordBatchReader + Send> = Box::new(
            RecordBatchIterator::new(std::iter::once(Ok(batch)), schema),
        );
        let mut builder = table.merge_insert(&[cols::ID]);
        builder
            .when_matched_update_all(None)
            .when_not_matched_insert_all();
        builder
            .execute(reader)
            .await
            .map_err(|e| KbError::Other(format!("lancedb merge_insert: {e}")))?;
        Ok(())
    }

    async fn search_by_vector(
        &self,
        query: &[f32],
        limit: usize,
        filter: &SearchFilter,
    ) -> KbResult<Vec<VectorHit>> {
        if query.len() != self.dim {
            return Err(KbError::DimensionMismatch {
                expected: self.dim,
                got: query.len(),
                index: 0,
            });
        }
        if limit == 0 {
            return Ok(Vec::new());
        }
        let table = self.table().await?;
        let mut q = table
            .vector_search(query.to_vec())
            .map_err(|e| KbError::Other(format!("lancedb vector_search: {e}")))?
            .distance_type(DistanceType::Cosine)
            .limit(limit)
            .select(Select::columns(&[
                cols::ID,
                cols::DOCUMENT_ID,
                cols::CONTENT,
                cols::SECTION,
                cols::CONTEXTUAL_PREFIX,
            ]));
        if let Some(expr) = build_filter_expr(filter) {
            q = q.only_if(expr);
        }

        let mut stream = q
            .execute()
            .await
            .map_err(|e| KbError::Other(format!("lancedb query execute: {e}")))?;

        let min_similarity = filter.min_similarity;
        let mut hits: Vec<VectorHit> = Vec::new();
        while let Some(batch) = stream
            .try_next()
            .await
            .map_err(|e| KbError::Other(format!("lancedb stream: {e}")))?
        {
            extract_hits(&batch, min_similarity, &mut hits)?;
        }
        Ok(hits)
    }

    async fn delete_chunks_by_document(&self, document_id: &DocumentId) -> KbResult<()> {
        let table = self.table().await?;
        let predicate = format!(
            "{} = '{}'",
            cols::DOCUMENT_ID,
            escape_sql_literal(&document_id.0)
        );
        table
            .delete(&predicate)
            .await
            .map_err(|e| KbError::Other(format!("lancedb delete: {e}")))?;
        Ok(())
    }

    async fn chunk_count(&self, document_id: &DocumentId) -> KbResult<usize> {
        let table = self.table().await?;
        let predicate = format!(
            "{} = '{}'",
            cols::DOCUMENT_ID,
            escape_sql_literal(&document_id.0)
        );
        table
            .count_rows(Some(predicate))
            .await
            .map_err(|e| KbError::Other(format!("lancedb count_rows: {e}")))
    }

    async fn chunk_counts(
        &self,
        ids: &[DocumentId],
    ) -> KbResult<HashMap<DocumentId, usize>> {
        // Iterate per-doc; LanceDB exposes count_rows(Option<filter>)
        // which is a fast scan against the document_id column. A single
        // batched aggregate query would be possible via the underlying
        // DataFusion plan, but it requires reaching past the lancedb
        // public surface and the per-doc loop is well within the
        // performance budget for typical libraries (< few thousand docs).
        let mut out = HashMap::with_capacity(ids.len());
        for id in ids {
            let c = self.chunk_count(id).await?;
            out.insert(id.clone(), c);
        }
        Ok(out)
    }

    async fn count_by_embedding_model(&self) -> KbResult<Vec<(Option<String>, usize)>> {
        // LanceDB exposes GROUP BY via its SQL layer, but the public Rust
        // API funnels everything through DataFusion plans without a
        // dedicated `SELECT ... GROUP BY` shortcut. Stream every row
        // (project only the model column to keep the scan cheap) and
        // tally in-memory — bounded by total chunk count.
        let table = self.table().await?;
        let mut stream = table
            .query()
            .select(Select::columns(&[cols::EMBEDDING_MODEL]))
            .execute()
            .await
            .map_err(|e| KbError::Other(format!("lancedb scan execute: {e}")))?;

        let mut counts: HashMap<Option<String>, usize> = HashMap::new();
        while let Some(batch) = stream
            .try_next()
            .await
            .map_err(|e| KbError::Other(format!("lancedb scan stream: {e}")))?
        {
            let col = batch
                .column_by_name(cols::EMBEDDING_MODEL)
                .ok_or_else(|| KbError::Other("missing embedding_model column".into()))?
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| KbError::Other("embedding_model not Utf8".into()))?;
            for i in 0..col.len() {
                let key = if col.is_null(i) {
                    None
                } else {
                    Some(col.value(i).to_string())
                };
                *counts.entry(key).or_insert(0) += 1;
            }
        }
        Ok(counts.into_iter().collect())
    }

    async fn list_chunks_for_re_embed(
        &self,
        batch_size: usize,
        after_id: Option<&str>,
        skip_model: Option<&str>,
    ) -> KbResult<Vec<(ChunkId, String, Option<String>)>> {
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        let mut clauses: Vec<String> = Vec::new();
        if let Some(after) = after_id {
            clauses.push(format!("{} > '{}'", cols::ID, escape_sql_literal(after)));
        }
        if let Some(skip) = skip_model {
            // Match the SQLite impl semantics: skip rows whose model
            // EQUALS the skip target, but still return rows whose model
            // is NULL (those have never been embedded).
            clauses.push(format!(
                "({col} IS NULL OR {col} != '{val}')",
                col = cols::EMBEDDING_MODEL,
                val = escape_sql_literal(skip)
            ));
        }

        let table = self.table().await?;
        let mut q = table
            .query()
            .select(Select::columns(&[
                cols::ID,
                cols::CONTENT,
                cols::EMBEDDING_MODEL,
            ]))
            .limit(batch_size);
        if !clauses.is_empty() {
            q = q.only_if(clauses.join(" AND "));
        }
        let mut stream = q
            .execute()
            .await
            .map_err(|e| KbError::Other(format!("lancedb re-embed scan: {e}")))?;

        let mut rows: Vec<(ChunkId, String, Option<String>)> = Vec::new();
        while let Some(batch) = stream
            .try_next()
            .await
            .map_err(|e| KbError::Other(format!("lancedb re-embed stream: {e}")))?
        {
            let id_col = downcast_string(&batch, cols::ID)?;
            let content_col = downcast_string(&batch, cols::CONTENT)?;
            let model_col = downcast_string(&batch, cols::EMBEDDING_MODEL)?;
            for i in 0..batch.num_rows() {
                let id = ChunkId(id_col.value(i).to_string());
                let content = content_col.value(i).to_string();
                let model = if model_col.is_null(i) {
                    None
                } else {
                    Some(model_col.value(i).to_string())
                };
                rows.push((id, content, model));
            }
        }
        // LanceDB does not guarantee result ordering by default, but the
        // re-embed contract walks by ascending chunk id. Sort here so
        // the caller's `after_id` cursor advances monotonically.
        rows.sort_by(|a, b| a.0 .0.cmp(&b.0 .0));
        rows.truncate(batch_size);
        Ok(rows)
    }

    async fn update_chunk_embedding(
        &self,
        chunk_id: &ChunkId,
        new_embedding: &[f32],
        new_model: &str,
    ) -> KbResult<()> {
        if new_embedding.len() != self.dim {
            return Err(KbError::DimensionMismatch {
                expected: self.dim,
                got: new_embedding.len(),
                index: 0,
            });
        }
        let table = self.table().await?;
        // LanceDB's update path runs the column expressions through
        // Lance's SQL planner, which only accepts plain numeric / string
        // literals inside an array literal (no `CAST(x AS FLOAT)` form).
        // Float32 vs Float64 type coercion is handled by the planner
        // when it sees a fixed-size-list target column.
        let mut vec_lit = String::with_capacity(new_embedding.len() * 8 + 2);
        vec_lit.push('[');
        for (i, v) in new_embedding.iter().enumerate() {
            if i > 0 {
                vec_lit.push_str(", ");
            }
            // Always emit a decimal point so the planner parses these
            // as floats rather than ints; `{:?}` on a finite f32 gives
            // "0.0" / "1.0" / "1.5" — which Lance accepts.
            vec_lit.push_str(&format!("{v:?}"));
        }
        vec_lit.push(']');
        let model_lit = format!("'{}'", escape_sql_literal(new_model));
        let id_pred = format!("{} = '{}'", cols::ID, escape_sql_literal(&chunk_id.0));

        table
            .update()
            .only_if(id_pred)
            .column(cols::EMBEDDING, vec_lit)
            .column(cols::EMBEDDING_MODEL, model_lit)
            .execute()
            .await
            .map_err(|e| KbError::Other(format!("lancedb update: {e}")))?;
        Ok(())
    }
}

/// Translate the orchestrator's [`SearchFilter`] into a LanceDB
/// `only_if` DataFusion expression. Returns `None` when no filter
/// applies (skipping the predicate keeps the query fast).
///
/// Category / group filters are not yet wired — they require a join on
/// a sidecar table that the trait split removed from this backend.
/// Today we honor only `document_ids`, matching the zvec impl's
/// `build_filter_expr` contract.
fn build_filter_expr(filter: &SearchFilter) -> Option<String> {
    let doc_ids = filter.document_ids.as_ref()?;
    if doc_ids.is_empty() {
        return None;
    }
    let parts: Vec<String> = doc_ids
        .iter()
        .map(|d| format!("'{}'", escape_sql_literal(&d.0)))
        .collect();
    Some(format!("{} IN ({})", cols::DOCUMENT_ID, parts.join(", ")))
}

/// Convert a single result `RecordBatch` from a vector query into
/// [`VectorHit`]s, applying the `min_similarity` cutoff if present.
fn extract_hits(
    batch: &RecordBatch,
    min_similarity: Option<f32>,
    out: &mut Vec<VectorHit>,
) -> KbResult<()> {
    let id_col = downcast_string(batch, cols::ID)?;
    let doc_col = downcast_string(batch, cols::DOCUMENT_ID)?;
    let content_col = downcast_string(batch, cols::CONTENT)?;
    let section_col = downcast_string(batch, cols::SECTION)?;
    let prefix_col = downcast_string(batch, cols::CONTEXTUAL_PREFIX)?;
    // `_distance` is auto-added by lancedb for vector queries; type is
    // Float32 when the underlying vector column is Float32.
    let distance_arr = batch
        .column_by_name("_distance")
        .ok_or_else(|| KbError::Other("missing _distance column".into()))?
        .as_any()
        .downcast_ref::<arrow_array::Float32Array>()
        .ok_or_else(|| KbError::Other("_distance not Float32".into()))?;

    for i in 0..batch.num_rows() {
        let distance = distance_arr.value(i);
        let similarity = 1.0 - distance;
        if let Some(min) = min_similarity {
            if similarity < min {
                continue;
            }
        }
        let section = if section_col.is_null(i) || section_col.value(i).is_empty() {
            None
        } else {
            Some(section_col.value(i).to_string())
        };
        let contextual_prefix = if prefix_col.is_null(i) || prefix_col.value(i).is_empty() {
            None
        } else {
            Some(prefix_col.value(i).to_string())
        };
        out.push(VectorHit {
            id: ChunkId(id_col.value(i).to_string()),
            document_id: DocumentId(doc_col.value(i).to_string()),
            content: content_col.value(i).to_string(),
            section,
            similarity,
            contextual_prefix,
        });
    }
    Ok(())
}

/// Downcast a `Utf8` column from a [`RecordBatch`] to [`StringArray`],
/// returning a typed `KbError::Other` if the column is missing or has
/// the wrong type. Centralized so each per-column site stays one line.
fn downcast_string<'a>(
    batch: &'a RecordBatch,
    name: &str,
) -> KbResult<&'a StringArray> {
    batch
        .column_by_name(name)
        .ok_or_else(|| KbError::Other(format!("missing column: {name}")))?
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| KbError::Other(format!("column {name} not Utf8")))
}

/// Escape a value for embedding in a DataFusion SQL string literal.
/// SQL standard: doubling the single quote. LanceDB's filter parser
/// follows the standard so this is enough — we never paste user input
/// into identifier positions, only inside `'...'` literals.
fn escape_sql_literal(v: &str) -> String {
    v.replace('\'', "''")
}
