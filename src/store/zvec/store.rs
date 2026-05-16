//! `VectorStore` trait impl for [`super::ZvecVectorStore`].
//!
//! Every method wraps the sync `zvec-bindings` API in
//! `tokio::task::spawn_blocking`. The underlying `Collection` is
//! internally thread-safe and `Send + Sync`, so an `Arc<Collection>`
//! clone hands cleanly into the blocking task without lifetime smuggling.
//!
//! Phase 2 functional scope: `store_chunks`, `search_by_vector`,
//! `delete_chunks_by_document`, `chunk_count` are fully implemented.
//! Other VectorStore methods return `KbError::Other` with a "not yet
//! implemented for zvec backend" message — Phase 4 will resolve once the
//! orchestrator routes maintenance ops to the right backend.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use zvec_bindings::{Collection, Doc, VectorQuery};

use super::{fields, ZvecVectorStore};
use crate::store::{SearchFilter, VectorHit, VectorStore};
use crate::{Chunk, ChunkId, DocumentId, KbError, KbResult};

/// Static "this maintenance op is not yet wired" message. Centralized so
/// changing the wording later only touches one site.
const UNIMPL_MSG: &str = "operation not yet implemented for zvec backend in v0.2";

#[async_trait]
impl VectorStore for ZvecVectorStore {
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
        // underlying Zvec collection so a partial batch can't leave
        // the index half-written.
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

        let collection: Arc<Collection> = self.collection.clone();
        let document_id_s = document_id.0.clone();
        let chunks_owned: Vec<Chunk> = chunks.to_vec();
        let embeddings_owned: Vec<Vec<f32>> = embeddings.to_vec();
        let embedding_model = embedding_model.to_string();

        tokio::task::spawn_blocking(move || -> KbResult<()> {
            let mut docs = Vec::with_capacity(chunks_owned.len());
            for (chunk, embedding) in chunks_owned.iter().zip(embeddings_owned.iter()) {
                let chunk_id = format!("{}_{}", document_id_s, chunk.metadata.chunk_index);
                let metadata_json = serde_json::to_string(&chunk.metadata)
                    .map_err(KbError::from)?;
                let mut doc = Doc::with_pk(&chunk_id);
                doc.set_vector(fields::VECTOR, embedding)
                    .map_err(|e| KbError::Other(format!("zvec set_vector: {e}")))?;
                doc.set_string(fields::DOCUMENT_ID, &document_id_s)
                    .map_err(|e| KbError::Other(format!("zvec set document_id: {e}")))?;
                doc.set_string(fields::CONTENT, &chunk.content)
                    .map_err(|e| KbError::Other(format!("zvec set content: {e}")))?;
                doc.set_string(
                    fields::SECTION,
                    chunk.metadata.section.as_deref().unwrap_or(""),
                )
                .map_err(|e| KbError::Other(format!("zvec set section: {e}")))?;
                doc.set_string(
                    fields::CONTEXTUAL_PREFIX,
                    chunk.metadata.contextual_prefix.as_deref().unwrap_or(""),
                )
                .map_err(|e| KbError::Other(format!("zvec set contextual_prefix: {e}")))?;
                doc.set_string(fields::EMBEDDING_MODEL, &embedding_model)
                    .map_err(|e| KbError::Other(format!("zvec set embedding_model: {e}")))?;
                doc.set_int64(fields::CHUNK_INDEX, chunk.metadata.chunk_index as i64)
                    .map_err(|e| KbError::Other(format!("zvec set chunk_index: {e}")))?;
                doc.set_string(fields::METADATA_JSON, &metadata_json)
                    .map_err(|e| KbError::Other(format!("zvec set metadata_json: {e}")))?;
                docs.push(doc);
            }
            // upsert (not insert) gives idempotent re-ingest: re-storing
            // the same chunk_id replaces the prior row instead of erroring.
            collection
                .upsert(&docs)
                .map_err(|e| KbError::Other(format!("zvec upsert: {e}")))?;
            collection
                .flush()
                .map_err(|e| KbError::Other(format!("zvec flush: {e}")))?;
            Ok(())
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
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
        let collection = self.collection.clone();
        let query_owned = query.to_vec();
        let filter_expr = build_filter_expr(filter);
        let min_similarity = filter.min_similarity;
        let limit_owned = limit;

        tokio::task::spawn_blocking(move || -> KbResult<Vec<VectorHit>> {
            let mut vq = VectorQuery::new(fields::VECTOR)
                .topk(limit_owned)
                .output_fields(&[
                    fields::DOCUMENT_ID,
                    fields::CONTENT,
                    fields::SECTION,
                    fields::CONTEXTUAL_PREFIX,
                ]);
            if let Some(expr) = filter_expr.as_deref() {
                vq = vq.filter(expr);
            }
            vq = vq
                .vector(&query_owned)
                .map_err(|e| KbError::Other(format!("zvec query vector: {e}")))?;

            let results = collection
                .query(vq)
                .map_err(|e| KbError::Other(format!("zvec query: {e}")))?;

            let mut hits = Vec::with_capacity(results.len());
            for doc in results.iter() {
                // zvec returns score as similarity when MetricType::Cosine
                // (the index we configured at create time); higher == better.
                let similarity = doc.score();
                if let Some(min) = min_similarity {
                    if similarity < min {
                        continue;
                    }
                }
                let chunk_id = doc.pk().to_string();
                let Some(document_id) = doc.get_string(fields::DOCUMENT_ID).map(str::to_string)
                else {
                    continue;
                };
                let content = doc
                    .get_string(fields::CONTENT)
                    .map(str::to_string)
                    .unwrap_or_default();
                let section = doc
                    .get_string(fields::SECTION)
                    .map(str::to_string)
                    .filter(|s| !s.is_empty());
                let contextual_prefix = doc
                    .get_string(fields::CONTEXTUAL_PREFIX)
                    .map(str::to_string)
                    .filter(|s| !s.is_empty());
                hits.push(VectorHit {
                    id: ChunkId(chunk_id),
                    document_id: DocumentId(document_id),
                    content,
                    section,
                    similarity,
                    contextual_prefix,
                });
            }
            Ok(hits)
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }

    async fn delete_chunks_by_document(&self, document_id: &DocumentId) -> KbResult<()> {
        let collection = self.collection.clone();
        let document_id_s = document_id.0.clone();
        tokio::task::spawn_blocking(move || -> KbResult<()> {
            let expr = format!(
                "{} == \"{}\"",
                fields::DOCUMENT_ID,
                escape_value(&document_id_s)
            );
            collection
                .delete_by_filter(&expr)
                .map_err(|e| KbError::Other(format!("zvec delete_by_filter: {e}")))?;
            collection
                .flush()
                .map_err(|e| KbError::Other(format!("zvec flush: {e}")))?;
            Ok(())
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }

    async fn chunk_count(&self, document_id: &DocumentId) -> KbResult<usize> {
        // Zvec doesn't expose a native `count(*) where filter` op in the
        // bindings — we approximate by running a no-op vector query with
        // a very large topk and counting the filtered results. Acceptable
        // for typical doc sizes (< few hundred chunks); a sidecar index
        // would be a Phase 4 refinement.
        let collection = self.collection.clone();
        let document_id_s = document_id.0.clone();
        let dim = self.dim;
        tokio::task::spawn_blocking(move || -> KbResult<usize> {
            let dummy = vec![0.0f32; dim];
            let expr = format!(
                "{} == \"{}\"",
                fields::DOCUMENT_ID,
                escape_value(&document_id_s)
            );
            // Cap at 10_000; if any single document needs more than that
            // we should switch to a sidecar index anyway.
            let vq = VectorQuery::new(fields::VECTOR)
                .topk(10_000)
                .filter(&expr)
                .vector(&dummy)
                .map_err(|e| KbError::Other(format!("zvec count query: {e}")))?;
            let results = collection
                .query(vq)
                .map_err(|e| KbError::Other(format!("zvec query: {e}")))?;
            Ok(results.len())
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }

    async fn chunk_counts(
        &self,
        ids: &[DocumentId],
    ) -> KbResult<HashMap<DocumentId, usize>> {
        // Naive: iterate per-doc. The trait surface allows this — a
        // future Phase 4 optimization could batch via a single OR'd
        // filter, but only if zvec's filter grammar supports it.
        let mut out = HashMap::with_capacity(ids.len());
        for id in ids {
            let c = self.chunk_count(id).await?;
            out.insert(id.clone(), c);
        }
        Ok(out)
    }

    async fn count_by_embedding_model(&self) -> KbResult<Vec<(Option<String>, usize)>> {
        Err(KbError::Other(format!(
            "count_by_embedding_model: {UNIMPL_MSG}"
        )))
    }

    async fn list_chunks_for_re_embed(
        &self,
        _batch_size: usize,
        _after_id: Option<&str>,
        _skip_model: Option<&str>,
    ) -> KbResult<Vec<(ChunkId, String, Option<String>)>> {
        Err(KbError::Other(format!(
            "list_chunks_for_re_embed: {UNIMPL_MSG}"
        )))
    }

    async fn update_chunk_embedding(
        &self,
        _chunk_id: &ChunkId,
        _new_embedding: &[f32],
        _new_model: &str,
    ) -> KbResult<()> {
        Err(KbError::Other(format!(
            "update_chunk_embedding: {UNIMPL_MSG}"
        )))
    }
}

/// Translate the orchestrator's [`SearchFilter`] into a Zvec filter
/// expression. Returns `None` when no filter applies (skip the predicate
/// to keep the query fast). Category/group filters are not yet wired —
/// they require a join on a sidecar table that the trait split removed
/// from this backend. Today we honor only `document_ids`.
fn build_filter_expr(filter: &SearchFilter) -> Option<String> {
    // Only document_ids works against the in-payload metadata. category /
    // group_ids require resolving allowed doc ids via MetadataStore;
    // Phase 4 will move that resolution into the orchestrator so this
    // backend stays oblivious. Today we honor whatever document_ids
    // arrive pre-filtered.
    let doc_ids = filter.document_ids.as_ref()?;
    if doc_ids.is_empty() {
        return None;
    }
    let parts: Vec<String> = doc_ids
        .iter()
        .map(|d| format!("{} == \"{}\"", fields::DOCUMENT_ID, escape_value(&d.0)))
        .collect();
    Some(parts.join(" or "))
}

/// Escape a value for embedding in a zvec filter string literal. Zvec's
/// filter grammar is C-like; backslash + double-quote are the entries we
/// have to neutralize so a hostile-looking id (`abc"def`) doesn't break
/// out of the quoted literal.
fn escape_value(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"")
}
