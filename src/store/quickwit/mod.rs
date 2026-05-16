//! Quickwit-backed [`crate::store::LexicalStore`] implementation.
//!
//! Quickwit is a distributed, search-only engine that ingests via REST
//! and stores its segments on cloud object storage. There is no
//! first-party Rust client crate, so we talk to it via `reqwest` against
//! the v1 REST API documented at
//! <https://quickwit.io/docs/reference/rest-api>.
//!
//! ## Layout
//!
//! - `mod.rs` — public [`QuickwitLexicalStore`] type, `connect`
//!   constructor that creates the index if missing, and helpers for the
//!   REST URL shape.
//! - `store.rs` — `impl LexicalStore for QuickwitLexicalStore` plus the
//!   small (de)serialization helpers for the search response.
//!
//! ## Index schema
//!
//! The default field for full-text search is `content`; `id` /
//! `document_id` are stored fast-fields so we can return them in hits
//! without a join. The mapping uses Quickwit's default-search-fields so
//! callers don't have to qualify the query.
//!
//! ## Lifecycle
//!
//! Quickwit's ingest path is append-only with a commit window controlled
//! by the index config. For tests we configure a 1-second commit_timeout
//! and expose [`LexicalStore::commit`] as a Quickwit `force_commit`
//! call. Delete is implemented via a delete-task that runs on the next
//! split merge — tests must `commit()` between unindex and search.

use serde::{Deserialize, Serialize};

use crate::{KbError, KbResult};

mod store;

/// Quickwit-backed [`crate::store::LexicalStore`]. Holds a `reqwest::
/// Client` + the base URL + the index id. All three are cheap to clone
/// — `reqwest::Client` is internally `Arc<Inner>` and the strings are
/// owned but small.
#[derive(Clone)]
pub struct QuickwitLexicalStore {
    pub(crate) client: reqwest::Client,
    pub(crate) base_url: String,
    pub(crate) index: String,
}

/// JSON payload sent to `POST /api/v1/indexes` when the index is
/// missing. Field types match Quickwit's reference for a "text" field
/// with `default_search_field: true` (the lexical engine targets it
/// when the query has no field qualifier).
#[derive(Serialize)]
struct IndexConfigPayload<'a> {
    version: &'a str,
    index_id: &'a str,
    doc_mapping: DocMapping<'a>,
    indexing_settings: IndexingSettings,
    search_settings: SearchSettings<'a>,
}

#[derive(Serialize)]
struct DocMapping<'a> {
    field_mappings: Vec<FieldMapping<'a>>,
}

#[derive(Serialize)]
struct FieldMapping<'a> {
    name: &'a str,
    #[serde(rename = "type")]
    kind: &'a str,
    fast: bool,
}

#[derive(Serialize)]
struct IndexingSettings {
    commit_timeout_secs: u64,
}

#[derive(Serialize)]
struct SearchSettings<'a> {
    default_search_fields: Vec<&'a str>,
}

/// Minimal shape for the `/indexes/{id}` GET response — we only check
/// existence, not parse the full schema.
#[derive(Deserialize)]
struct IndexResp {
    #[serde(rename = "index_config")]
    _index_config: serde_json::Value,
}

impl QuickwitLexicalStore {
    /// Connect to a Quickwit server and ensure the index exists. The
    /// caller picks the index id. Both the existence-probe and the
    /// create call are idempotent.
    ///
    /// **Fail-fast:** every reqwest / status error surfaces through
    /// [`KbError::Other`] without leaking the URL.
    pub async fn connect(base_url: &str, index: &str) -> KbResult<Self> {
        let client = reqwest::Client::builder()
            .build()
            .map_err(|e| KbError::Other(format!("quickwit client build: {e}")))?;
        let store = Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            index: index.to_string(),
        };
        store.ensure_index().await?;
        Ok(store)
    }

    /// Create the index on Quickwit if it doesn't already exist. The
    /// `GET /api/v1/indexes/{id}` probe returns 404 for a missing index
    /// — we treat that as "create" rather than a hard error.
    async fn ensure_index(&self) -> KbResult<()> {
        let probe = self
            .client
            .get(format!("{}/api/v1/indexes/{}", self.base_url, self.index))
            .send()
            .await
            .map_err(|e| KbError::Other(format!("quickwit probe: {e}")))?;
        if probe.status().is_success() {
            // Validate the shape so a manually-misconfigured index
            // surfaces at boot instead of on first search.
            let _info: IndexResp = probe
                .json()
                .await
                .map_err(|e| KbError::Other(format!("quickwit probe parse: {e}")))?;
            return Ok(());
        }
        if probe.status().as_u16() != 404 {
            return Err(KbError::Other(format!(
                "quickwit probe failed: status={}",
                probe.status()
            )));
        }

        let config = IndexConfigPayload {
            version: "0.8",
            index_id: &self.index,
            doc_mapping: DocMapping {
                field_mappings: vec![
                    FieldMapping {
                        name: "id",
                        kind: "text",
                        fast: true,
                    },
                    FieldMapping {
                        name: "document_id",
                        kind: "text",
                        fast: true,
                    },
                    FieldMapping {
                        name: "content",
                        kind: "text",
                        fast: false,
                    },
                ],
            },
            indexing_settings: IndexingSettings {
                commit_timeout_secs: 1,
            },
            search_settings: SearchSettings {
                default_search_fields: vec!["content"],
            },
        };
        let resp = self
            .client
            .post(format!("{}/api/v1/indexes", self.base_url))
            .json(&config)
            .send()
            .await
            .map_err(|e| KbError::Other(format!("quickwit create-index: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(KbError::Other(format!(
                "quickwit create-index status={status}: {body}"
            )));
        }
        Ok(())
    }
}
