//! `VectorStore` trait impl for [`super::QdrantVectorStore`].
//!
//! Every method is a single gRPC round-trip. Filtering (by document_id)
//! is built via Qdrant's `Filter::must` / `Condition::matches` so the
//! orchestrator can pass through a [`crate::store::SearchFilter`]
//! without us hand-rolling the protobuf scaffolding.

use std::collections::HashMap;

use async_trait::async_trait;
use qdrant_client::qdrant::{
    Condition, DeletePointsBuilder, Filter, PointStruct, QueryPointsBuilder, ScrollPointsBuilder,
    UpsertPointsBuilder, Value,
};
use qdrant_client::Payload;

use super::{chunk_point_id, count_builder, QdrantVectorStore};
use crate::store::{SearchFilter, VectorHit, VectorStore};
use crate::{Chunk, ChunkId, DocumentId, KbError, KbResult};

/// Payload field names — kept as `const` so the schema is grep-friendly
/// and a refactor breaks at the call site instead of silently mismatching
/// keys across read/write paths.
const F_DOCUMENT_ID: &str = "document_id";
const F_CONTENT: &str = "content";
const F_SECTION: &str = "section";
const F_CONTEXTUAL_PREFIX: &str = "contextual_prefix";
const F_EMBEDDING_MODEL: &str = "embedding_model";
const F_CHUNK_INDEX: &str = "chunk_index";
const F_CHUNK_ID: &str = "chunk_id";

/// Extract a String from a Qdrant `Value::Kind::StringValue`. Returns
/// None for missing keys or non-string types — the caller decides
/// whether that's an error or an expected empty field.
fn payload_str<'a>(p: &'a HashMap<String, Value>, key: &str) -> Option<&'a str> {
    use qdrant_client::qdrant::value::Kind;
    match p.get(key)?.kind.as_ref()? {
        Kind::StringValue(s) => Some(s.as_str()),
        _ => None,
    }
}

/// Build the payload for a single chunk write. Centralized so the
/// `store_chunks` + `update_chunk_embedding` paths produce identical
/// keys.
fn build_payload(
    chunk_id: &ChunkId,
    document_id: &DocumentId,
    chunk: &Chunk,
    embedding_model: &str,
) -> Payload {
    let mut p = Payload::new();
    p.insert(F_CHUNK_ID, chunk_id.0.clone());
    p.insert(F_DOCUMENT_ID, document_id.0.clone());
    p.insert(F_CONTENT, chunk.content.clone());
    if let Some(section) = &chunk.metadata.section {
        p.insert(F_SECTION, section.clone());
    }
    if let Some(prefix) = &chunk.metadata.contextual_prefix {
        p.insert(F_CONTEXTUAL_PREFIX, prefix.clone());
    }
    p.insert(F_EMBEDDING_MODEL, embedding_model.to_string());
    p.insert(F_CHUNK_INDEX, chunk.metadata.chunk_index as i64);
    p
}

#[async_trait]
impl VectorStore for QdrantVectorStore {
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

        // Dimension check at the boundary so a wrong-model call doesn't
        // make Qdrant reject the batch midway — mirrors the SqliteStore
        // contract.
        for (i, vec) in embeddings.iter().enumerate() {
            if vec.len() != self.dim {
                return Err(KbError::DimensionMismatch {
                    expected: self.dim,
                    got: vec.len(),
                    index: i,
                });
            }
        }

        let points: Vec<PointStruct> = chunks
            .iter()
            .zip(embeddings.iter())
            .map(|(chunk, vec)| {
                // chunk_id mirrors the SqliteStore scheme: doc_id +
                // chunk_index. The orchestrator does not surface
                // chunk_id back so we own its shape entirely.
                let chunk_id = ChunkId(format!("{}_{}", document_id.0, chunk.metadata.chunk_index));
                let pid = chunk_point_id(&chunk_id);
                let payload = build_payload(&chunk_id, document_id, chunk, embedding_model);
                PointStruct::new(pid, vec.clone(), payload)
            })
            .collect();

        self.client
            .upsert_points(UpsertPointsBuilder::new(&self.collection, points).wait(true))
            .await
            .map_err(|e| KbError::Other(format!("qdrant upsert: {e}")))?;
        Ok(())
    }

    async fn search_by_vector(
        &self,
        query: &[f32],
        limit: usize,
        filter: &SearchFilter,
    ) -> KbResult<Vec<VectorHit>> {
        let mut builder = QueryPointsBuilder::new(&self.collection)
            .query(query.to_vec())
            .limit(limit as u64)
            .with_payload(true);

        // Only document_ids is honored at the Qdrant layer — the rest of
        // the SearchFilter fields (category, group_ids) are resolved by
        // the orchestrator against MetadataStore before passing the
        // final allow-list here.
        if let Some(ids) = &filter.document_ids {
            let id_strings: Vec<String> = ids.iter().map(|d| d.0.clone()).collect();
            builder =
                builder.filter(Filter::must([Condition::matches(F_DOCUMENT_ID, id_strings)]));
        }

        let response = self
            .client
            .query(builder)
            .await
            .map_err(|e| KbError::Other(format!("qdrant query: {e}")))?;

        let mut hits = Vec::with_capacity(response.result.len());
        for sp in response.result {
            let payload = sp.payload;
            let doc_id = payload_str(&payload, F_DOCUMENT_ID)
                .ok_or_else(|| KbError::Other("qdrant hit missing document_id".into()))?
                .to_string();
            let content = payload_str(&payload, F_CONTENT)
                .ok_or_else(|| KbError::Other("qdrant hit missing content".into()))?
                .to_string();
            let chunk_id = payload_str(&payload, F_CHUNK_ID)
                .ok_or_else(|| KbError::Other("qdrant hit missing chunk_id".into()))?
                .to_string();
            let section = payload_str(&payload, F_SECTION).map(str::to_string);
            let contextual_prefix = payload_str(&payload, F_CONTEXTUAL_PREFIX).map(str::to_string);

            // Apply the min_similarity gate post-hoc — Qdrant has a
            // `score_threshold` builder option but our trait routes the
            // threshold through SearchFilter so we filter here for
            // parity with the SQLite impl.
            if let Some(min) = filter.min_similarity {
                if sp.score < min {
                    continue;
                }
            }

            hits.push(VectorHit {
                id: ChunkId(chunk_id),
                document_id: DocumentId(doc_id),
                content,
                section,
                similarity: sp.score,
                contextual_prefix,
            });
        }
        Ok(hits)
    }

    async fn delete_chunks_by_document(&self, document_id: &DocumentId) -> KbResult<()> {
        let filter = Filter::must([Condition::matches(
            F_DOCUMENT_ID,
            document_id.0.clone(),
        )]);
        self.client
            .delete_points(DeletePointsBuilder::new(&self.collection).points(filter).wait(true))
            .await
            .map_err(|e| KbError::Other(format!("qdrant delete: {e}")))?;
        Ok(())
    }

    async fn chunk_count(&self, document_id: &DocumentId) -> KbResult<usize> {
        let filter = Filter::must([Condition::matches(
            F_DOCUMENT_ID,
            document_id.0.clone(),
        )]);
        let resp = self
            .client
            .count(count_builder(&self.collection).filter(filter))
            .await
            .map_err(|e| KbError::Other(format!("qdrant count: {e}")))?;
        Ok(resp
            .result
            .map(|r| r.count as usize)
            .unwrap_or(0))
    }

    async fn chunk_counts(
        &self,
        ids: &[DocumentId],
    ) -> KbResult<HashMap<DocumentId, usize>> {
        // Qdrant has no batch-count primitive; issue one filtered count
        // per doc id in parallel. Caller batches sanely upstream so this
        // doesn't blow up.
        let mut out = HashMap::with_capacity(ids.len());
        for id in ids {
            let n = self.chunk_count(id).await?;
            out.insert(id.clone(), n);
        }
        Ok(out)
    }

    async fn count_by_embedding_model(&self) -> KbResult<Vec<(Option<String>, usize)>> {
        // Scroll the whole collection and aggregate in Rust. Qdrant has
        // a `recommend` / `facet` API but neither covers a free-form
        // group-by on a payload field; scrolling is the documented
        // approach for full-collection aggregation.
        let mut tallies: HashMap<Option<String>, usize> = HashMap::new();
        let mut offset: Option<qdrant_client::qdrant::PointId> = None;
        loop {
            let mut builder = ScrollPointsBuilder::new(&self.collection)
                .with_payload(true)
                .with_vectors(false)
                .limit(1000);
            if let Some(off) = offset.clone() {
                builder = builder.offset(off);
            }
            let resp = self
                .client
                .scroll(builder)
                .await
                .map_err(|e| KbError::Other(format!("qdrant scroll: {e}")))?;
            for point in &resp.result {
                let model = payload_str(&point.payload, F_EMBEDDING_MODEL).map(str::to_string);
                *tallies.entry(model).or_insert(0) += 1;
            }
            match resp.next_page_offset {
                Some(next) => offset = Some(next),
                None => break,
            }
        }
        Ok(tallies.into_iter().collect())
    }

    async fn list_chunks_for_re_embed(
        &self,
        batch_size: usize,
        after_id: Option<&str>,
        skip_model: Option<&str>,
    ) -> KbResult<Vec<(ChunkId, String, Option<String>)>> {
        let mut builder = ScrollPointsBuilder::new(&self.collection)
            .with_payload(true)
            .with_vectors(false)
            .limit(batch_size as u32);

        // `after_id` is treated as the *chunk_id* string (matches the
        // SQLite impl); we derive the PointId UUID the same way the
        // writes did and hand it to Qdrant as the offset.
        if let Some(chunk_id) = after_id {
            builder = builder.offset(chunk_point_id(&ChunkId(chunk_id.to_string())));
        }

        if let Some(skip) = skip_model {
            // Qdrant doesn't have "field != value" as a direct
            // condition, so model the exclusion via `must_not`.
            builder = builder.filter(Filter::must_not([Condition::matches(
                F_EMBEDDING_MODEL,
                skip.to_string(),
            )]));
        }

        let resp = self
            .client
            .scroll(builder)
            .await
            .map_err(|e| KbError::Other(format!("qdrant scroll: {e}")))?;

        let mut out = Vec::with_capacity(resp.result.len());
        for point in resp.result {
            let chunk_id = payload_str(&point.payload, F_CHUNK_ID)
                .ok_or_else(|| KbError::Other("qdrant point missing chunk_id".into()))?
                .to_string();
            let content = payload_str(&point.payload, F_CONTENT)
                .ok_or_else(|| KbError::Other("qdrant point missing content".into()))?
                .to_string();
            let prefix = payload_str(&point.payload, F_CONTEXTUAL_PREFIX).map(str::to_string);
            out.push((ChunkId(chunk_id), content, prefix));
        }
        Ok(out)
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
        // Read the existing payload so we don't clobber non-vector
        // fields. Qdrant has a `set_payload` that merges, but the
        // simplest correctness-preserving path is read-modify-upsert:
        // one extra round-trip for an operation that is already off
        // the hot path (re-embed is a maintenance job).
        let pid = chunk_point_id(chunk_id);

        // Fetch the existing point's payload to preserve doc-related
        // fields. Use scroll with a HasId filter for a single point.
        let resp = self
            .client
            .scroll(
                ScrollPointsBuilder::new(&self.collection)
                    .with_payload(true)
                    .with_vectors(false)
                    .filter(Filter::must([Condition::has_id([pid.clone()])]))
                    .limit(1),
            )
            .await
            .map_err(|e| KbError::Other(format!("qdrant scroll-for-update: {e}")))?;
        let existing = resp
            .result
            .into_iter()
            .next()
            .ok_or_else(|| KbError::NotFound(format!("chunk {}", chunk_id.0)))?;

        let mut payload = Payload::new();
        for (k, v) in existing.payload {
            payload.insert(k, v);
        }
        // Overwrite the embedding-model tag — caller has explicitly
        // re-embedded with a different model.
        payload.insert(F_EMBEDDING_MODEL, new_model.to_string());

        let point = PointStruct::new(pid, new_embedding.to_vec(), payload);
        self.client
            .upsert_points(
                UpsertPointsBuilder::new(&self.collection, vec![point]).wait(true),
            )
            .await
            .map_err(|e| KbError::Other(format!("qdrant re-embed upsert: {e}")))?;
        Ok(())
    }
}
