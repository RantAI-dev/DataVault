//! v0.2 trait-split impls for [`super::SqliteStore`].
//!
//! One impl block per new trait — [`MetadataStore`], [`VectorStore`],
//! [`LexicalStore`] — each delegating to the same `*_impl` inherent
//! methods the legacy [`crate::store::KbStore`] impl in `trait_impl.rs`
//! already uses. The legacy block stays during the migration so callers
//! holding `Arc<dyn KbStore>` keep working; once every caller is on
//! [`crate::store::DataLayer`] the legacy block + the deprecated trait
//! are removed in one follow-up.
//!
//! GraphStore is intentionally NOT implemented — SqliteStore does not
//! own a graph backend in v0.2. The trait exists so v0.3 backends have
//! a target shape; until then [`crate::store::DataLayer::graph`] stays
//! `None`.

use std::collections::HashMap;

use async_trait::async_trait;

use super::SqliteStore;
use crate::store::{Bm25Hit, LexicalStore, MetadataStore, SearchFilter, VectorHit, VectorStore};
use crate::{Chunk, ChunkId, Document, DocumentId, KbResult};

#[async_trait]
impl MetadataStore for SqliteStore {
    async fn create_document(&self, doc: &Document) -> KbResult<()> {
        self.create_document_impl(doc).await
    }

    async fn get_document(&self, id: &DocumentId) -> KbResult<Option<Document>> {
        self.get_document_impl(id).await
    }

    async fn update_document(&self, doc: &Document) -> KbResult<()> {
        self.update_document_impl(doc).await
    }

    async fn delete_document(&self, id: &DocumentId, soft: bool) -> KbResult<()> {
        self.delete_document_impl(id, soft).await
    }

    async fn list_documents(&self, organization_id: Option<&str>) -> KbResult<Vec<Document>> {
        self.list_documents_impl(organization_id).await
    }

    async fn record_retrieval_hits(&self, ids: &[DocumentId]) -> KbResult<()> {
        self.record_retrieval_hits_impl(ids).await
    }

    async fn get_documents_batch(&self, ids: &[DocumentId]) -> KbResult<Vec<Document>> {
        self.get_documents_batch_impl(ids).await
    }
}

#[async_trait]
impl VectorStore for SqliteStore {
    async fn store_chunks(
        &self,
        document_id: &DocumentId,
        chunks: &[Chunk],
        embeddings: &[Vec<f32>],
        embedding_model: &str,
    ) -> KbResult<()> {
        self.store_chunks_impl(document_id, chunks, embeddings, embedding_model)
            .await
    }

    async fn search_by_vector(
        &self,
        query: &[f32],
        limit: usize,
        filter: &SearchFilter,
    ) -> KbResult<Vec<VectorHit>> {
        self.search_by_vector_hits_impl(query, limit, filter).await
    }

    async fn delete_chunks_by_document(&self, document_id: &DocumentId) -> KbResult<()> {
        self.delete_chunks_by_document_impl(document_id).await
    }

    async fn chunk_count(&self, document_id: &DocumentId) -> KbResult<usize> {
        self.chunk_count_impl(document_id).await
    }

    async fn chunk_counts(&self, ids: &[DocumentId]) -> KbResult<HashMap<DocumentId, usize>> {
        self.chunk_counts_impl(ids).await
    }

    async fn count_by_embedding_model(&self) -> KbResult<Vec<(Option<String>, usize)>> {
        self.count_by_embedding_model_impl().await
    }

    async fn list_chunks_for_re_embed(
        &self,
        batch_size: usize,
        after_id: Option<&str>,
        skip_model: Option<&str>,
    ) -> KbResult<Vec<(ChunkId, String, Option<String>)>> {
        self.list_chunks_for_re_embed_impl(batch_size, after_id, skip_model)
            .await
    }

    async fn update_chunk_embedding(
        &self,
        chunk_id: &ChunkId,
        new_embedding: &[f32],
        new_model: &str,
    ) -> KbResult<()> {
        self.update_chunk_embedding_impl(chunk_id, new_embedding, new_model)
            .await
    }
}

#[async_trait]
impl LexicalStore for SqliteStore {
    async fn bm25_search(&self, query: &str, limit: usize) -> KbResult<Vec<Bm25Hit>> {
        self.bm25_search_impl(query, limit).await
    }

    /// No-op: FTS5 triggers (`chunk_ai` / `chunk_ad` / `chunk_au`, see
    /// `schema.rs::migrate`) mirror every chunk insert into the `chunk_fts`
    /// virtual table inside the same transaction as the chunk row write.
    /// The orchestrator still calls `index_chunk` so the trait contract is
    /// uniform across backends, but the body has nothing to do here.
    async fn index_chunk(
        &self,
        _chunk_id: &ChunkId,
        _document_id: &DocumentId,
        _content: &str,
    ) -> KbResult<()> {
        Ok(())
    }

    /// No-op for the same reason as `index_chunk`: the `chunk_ad` AFTER
    /// DELETE trigger removes the FTS row whenever a chunk row is deleted.
    async fn unindex_chunk(&self, _chunk_id: &ChunkId) -> KbResult<()> {
        Ok(())
    }

    /// SQLite commits per transaction inside the `*_impl` methods. There is
    /// no batched / deferred index state to flush, so this is a no-op.
    async fn commit(&self) -> KbResult<()> {
        Ok(())
    }
}
