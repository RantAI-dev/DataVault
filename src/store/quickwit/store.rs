//! `LexicalStore` trait impl for [`super::QuickwitLexicalStore`].
//!
//! All operations are HTTP POSTs to the Quickwit REST API:
//!
//! - `index_chunk` → `POST /api/v1/{index}/ingest` (NDJSON body)
//! - `unindex_chunk` → `POST /api/v1/{index}/delete-tasks` (Lucene-style
//!   query: `id:<chunk_id>`)
//! - `commit` → `POST /api/v1/{index}/ingest?commit=force` with an
//!   empty body to flush pending uncommitted documents. Quickwit also
//!   auto-commits on `commit_timeout_secs`; the explicit call exists so
//!   tests can observe writes synchronously.
//! - `bm25_search` → `POST /api/v1/{index}/search` (BM25 scoring is the
//!   default; we request the `id` + `document_id` + `content` fast
//!   fields).

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use super::QuickwitLexicalStore;
use crate::store::{Bm25Hit, LexicalStore};
use crate::{ChunkId, DocumentId, KbError, KbResult};

/// Single ingest document. NDJSON-encoded per line by the ingest body
/// — `index_chunk` writes exactly one row at a time.
#[derive(Serialize)]
struct IngestDoc<'a> {
    id: &'a str,
    document_id: &'a str,
    content: &'a str,
}

/// Search request body — Quickwit accepts the query string as either a
/// URL param or a JSON body. JSON keeps the call site uniform with the
/// ingest path.
#[derive(Serialize)]
struct SearchRequest<'a> {
    query: &'a str,
    max_hits: u64,
}

/// Search response. We only need the `hits` array.
#[derive(Deserialize)]
struct SearchResponse {
    hits: Vec<SearchHit>,
}

/// Single search hit. Quickwit returns the stored doc as `document` and
/// the BM25 score as `_score`. We carry only the fields the trait needs.
#[derive(Deserialize)]
struct SearchHit {
    #[serde(default)]
    document: SearchHitDoc,
    #[serde(rename = "_score", default)]
    score: f32,
}

#[derive(Deserialize, Default)]
struct SearchHitDoc {
    #[serde(default)]
    id: Vec<String>,
    #[serde(default)]
    document_id: Vec<String>,
    #[serde(default)]
    content: Vec<String>,
}

/// Helper: pull the first element out of a Quickwit `Vec<String>` fast
/// field, or return an empty string. Quickwit returns text fields as
/// arrays even for single-valued definitions.
fn first(v: &[String]) -> String {
    v.first().cloned().unwrap_or_default()
}

#[async_trait]
impl LexicalStore for QuickwitLexicalStore {
    async fn bm25_search(&self, query: &str, limit: usize) -> KbResult<Vec<Bm25Hit>> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let req = SearchRequest {
            query,
            max_hits: limit as u64,
        };
        let resp = self
            .client
            .post(format!(
                "{}/api/v1/{}/search",
                self.base_url, self.index
            ))
            .json(&req)
            .send()
            .await
            .map_err(|e| KbError::Other(format!("quickwit search: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(KbError::Other(format!(
                "quickwit search status={status}: {body}"
            )));
        }
        let body: SearchResponse = resp
            .json()
            .await
            .map_err(|e| KbError::Other(format!("quickwit search parse: {e}")))?;

        let hits = body
            .hits
            .into_iter()
            .map(|h| Bm25Hit {
                id: ChunkId(first(&h.document.id)),
                document_id: DocumentId(first(&h.document.document_id)),
                content: first(&h.document.content),
                score: h.score,
            })
            .collect();
        Ok(hits)
    }

    async fn index_chunk(
        &self,
        chunk_id: &ChunkId,
        document_id: &DocumentId,
        content: &str,
    ) -> KbResult<()> {
        let doc = IngestDoc {
            id: &chunk_id.0,
            document_id: &document_id.0,
            content,
        };
        // NDJSON ingest: one JSON object per line. For a single row we
        // serialize once with no trailing newline (Quickwit accepts both).
        let body = serde_json::to_string(&doc)?;
        let resp = self
            .client
            .post(format!(
                "{}/api/v1/{}/ingest",
                self.base_url, self.index
            ))
            .header("Content-Type", "application/json")
            .body(body)
            .send()
            .await
            .map_err(|e| KbError::Other(format!("quickwit ingest: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let bodytxt = resp.text().await.unwrap_or_default();
            return Err(KbError::Other(format!(
                "quickwit ingest status={status}: {bodytxt}"
            )));
        }
        Ok(())
    }

    async fn unindex_chunk(&self, chunk_id: &ChunkId) -> KbResult<()> {
        // Quickwit deletes via a delete-task referencing a Lucene-style
        // query. The task is async — the actual segments are rewritten
        // on the next split merge. Callers that need immediate
        // unsearchability must call commit() after.
        let body = serde_json::json!({
            "query": format!("id:{}", chunk_id.0),
        });
        let resp = self
            .client
            .post(format!(
                "{}/api/v1/{}/delete-tasks",
                self.base_url, self.index
            ))
            .json(&body)
            .send()
            .await
            .map_err(|e| KbError::Other(format!("quickwit delete-task: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let bodytxt = resp.text().await.unwrap_or_default();
            return Err(KbError::Other(format!(
                "quickwit delete-task status={status}: {bodytxt}"
            )));
        }
        Ok(())
    }

    async fn commit(&self) -> KbResult<()> {
        // `?commit=force` flushes the in-memory ingest buffer to a split
        // and refreshes the searcher. Empty body — Quickwit accepts a
        // commit with zero new documents.
        let resp = self
            .client
            .post(format!(
                "{}/api/v1/{}/ingest?commit=force",
                self.base_url, self.index
            ))
            .header("Content-Type", "application/json")
            .body("")
            .send()
            .await
            .map_err(|e| KbError::Other(format!("quickwit commit: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let bodytxt = resp.text().await.unwrap_or_default();
            return Err(KbError::Other(format!(
                "quickwit commit status={status}: {bodytxt}"
            )));
        }
        Ok(())
    }
}
