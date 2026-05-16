//! `LexicalStore` trait impl for [`super::TantivyLexicalStore`].
//!
//! Every public method wraps the underlying sync Tantivy API in
//! `tokio::task::spawn_blocking` so we never park the runtime on disk I/O.
//! The cloned `Arc<Mutex<IndexWriter>>` + cheap `IndexReader` clones make
//! that safe — neither type holds borrows back into `self`.

use async_trait::async_trait;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::Value;
use tantivy::{TantivyDocument, Term};

use super::TantivyLexicalStore;
use crate::store::{Bm25Hit, LexicalStore};
use crate::{ChunkId, DocumentId, KbError, KbResult};

#[async_trait]
impl LexicalStore for TantivyLexicalStore {
    async fn bm25_search(&self, query: &str, limit: usize) -> KbResult<Vec<Bm25Hit>> {
        if query.trim().is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        // Clone cheap handles into the blocking task — neither type
        // borrows from `self`.
        let reader = self.reader.clone();
        let fields = self.fields;
        // QueryParser is keyed off the Index, not the reader. Fetch it
        // from the searcher's index handle inside the blocking task.
        let query_str = query.to_string();

        tokio::task::spawn_blocking(move || -> KbResult<Vec<Bm25Hit>> {
            // ReloadPolicy::OnCommitWithDelay refreshes the reader after
            // every commit — so the searcher here sees writes flushed by
            // `commit` calls that completed before this method was called.
            let searcher = reader.searcher();
            let parser = QueryParser::for_index(searcher.index(), vec![fields.content]);
            let parsed = parser
                .parse_query(&query_str)
                .map_err(|e| KbError::Other(format!("tantivy parse: {e}")))?;
            // Tantivy 0.26 split TopDocs into "needs an ordering" — we
            // want BM25 score ordering, which `.order_by_score()` gives us
            // back as a proper `Collector<Fruit = Vec<(Score, DocAddress)>>`.
            let top = searcher
                .search(&parsed, &TopDocs::with_limit(limit).order_by_score())
                .map_err(|e| KbError::Other(format!("tantivy search: {e}")))?;

            let mut out = Vec::with_capacity(top.len());
            for (score, addr) in top {
                let doc: TantivyDocument = searcher
                    .doc(addr)
                    .map_err(|e| KbError::Other(format!("tantivy doc fetch: {e}")))?;
                // Stored fields are returned as field values — pull the
                // first stored value for each, dropping the hit if the
                // schema invariant fails (shouldn't happen unless the
                // index was hand-edited).
                let id = first_str(&doc, fields.id);
                let document_id = first_str(&doc, fields.document_id);
                let content = first_str(&doc, fields.content);
                let (Some(id), Some(document_id), Some(content)) = (id, document_id, content)
                else {
                    continue;
                };
                out.push(Bm25Hit {
                    id: ChunkId(id),
                    document_id: DocumentId(document_id),
                    content,
                    score,
                });
            }
            Ok(out)
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }

    async fn index_chunk(
        &self,
        chunk_id: &ChunkId,
        document_id: &DocumentId,
        content: &str,
    ) -> KbResult<()> {
        let writer = self.writer.clone();
        let fields = self.fields;
        let chunk_id_s = chunk_id.0.clone();
        let document_id_s = document_id.0.clone();
        let content_s = content.to_string();

        // Acquire the writer Mutex on the tokio side so the blocking task
        // can use a blocking_lock without contending on the async runtime.
        let guard = writer.lock_owned().await;
        tokio::task::spawn_blocking(move || -> KbResult<()> {
            let writer = guard;
            // Delete-then-add gives us upsert semantics: re-indexing a
            // chunk with the same id wipes the previous doc. Without this
            // a re-embed of the same chunk_id leaves two FTS rows behind.
            let id_term = Term::from_field_text(fields.id, &chunk_id_s);
            writer.delete_term(id_term);

            let mut doc = TantivyDocument::default();
            doc.add_text(fields.id, &chunk_id_s);
            doc.add_text(fields.document_id, &document_id_s);
            doc.add_text(fields.content, &content_s);
            writer
                .add_document(doc)
                .map_err(|e| KbError::Other(format!("tantivy add: {e}")))?;
            Ok(())
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }

    async fn unindex_chunk(&self, chunk_id: &ChunkId) -> KbResult<()> {
        let writer = self.writer.clone();
        let fields = self.fields;
        let chunk_id_s = chunk_id.0.clone();

        let guard = writer.lock_owned().await;
        tokio::task::spawn_blocking(move || -> KbResult<()> {
            let writer = guard;
            let id_term = Term::from_field_text(fields.id, &chunk_id_s);
            writer.delete_term(id_term);
            Ok(())
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }

    async fn commit(&self) -> KbResult<()> {
        let writer = self.writer.clone();
        let reader = self.reader.clone();
        let mut guard = writer.lock_owned().await;
        tokio::task::spawn_blocking(move || -> KbResult<()> {
            writer_commit(&mut guard)?;
            // Forcing a reload here makes the just-committed segment
            // visible to subsequent searches without waiting on the
            // OnCommitWithDelay refresh window — important for test
            // determinism (write → search must see the write).
            reader
                .reload()
                .map_err(|e| KbError::Other(format!("tantivy reload: {e}")))?;
            Ok(())
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }
}

fn writer_commit(writer: &mut tantivy::IndexWriter) -> KbResult<()> {
    writer
        .commit()
        .map(|_| ())
        .map_err(|e| KbError::Other(format!("tantivy commit: {e}")))
}

/// Pull the first stored text value for `field` out of `doc`, if any.
/// Tantivy 0.26 returns stored fields as `Value` enums whose `.as_str()`
/// only yields the string for the textual variant — every other variant
/// (bool / i64 / etc.) returns `None`, so this is also a runtime schema
/// guard.
fn first_str(doc: &TantivyDocument, field: tantivy::schema::Field) -> Option<String> {
    doc.get_first(field).and_then(|v| v.as_str()).map(str::to_string)
}
