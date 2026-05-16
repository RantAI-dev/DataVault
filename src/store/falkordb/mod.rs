//! FalkorDB-backed [`crate::store::GraphStore`] implementation.
//!
//! FalkorDB is a graph database packaged as a Redis Module: clients
//! connect via the Redis protocol and issue Cypher queries via the
//! `GRAPH.QUERY` / `GRAPH.RO_QUERY` commands. The `falkordb` crate (v0.2)
//! wraps the `redis` crate with a Cypher-friendly builder and is what
//! this backend uses.
//!
//! ## Layout
//!
//! - `mod.rs` — public [`FalkorGraphStore`] type + `connect` constructor.
//! - `store.rs` — `impl GraphStore for FalkorGraphStore` plus the Cypher
//!   query strings.
//!
//! ## Concurrency note
//!
//! `falkordb::AsyncGraph::query` requires `&mut self`, but the trait
//! impl methods take `&self`. We work around this by re-selecting the
//! graph from the client on each call — `select_graph` is cheap
//! (`Arc` clone + name) and the client pool serializes the underlying
//! connection. The trade-off is one extra method call per operation;
//! the alternative (storing the graph behind an async `Mutex`) would
//! serialize *all* graph traffic instead of letting the connection pool
//! interleave reads.
//!
//! ## Parameter escaping
//!
//! `falkordb::QueryBuilder::with_params` inlines the value verbatim into
//! the Cypher prefix as `CYPHER name=value`, with no escaping. We can't
//! rely on it for arbitrary user strings. Instead we build the Cypher
//! query in Rust with `escape_cypher_str` on every parameter so single
//! quotes and backslashes don't break the parser.

use falkordb::{FalkorAsyncClient, FalkorClientBuilder};

use crate::{KbError, KbResult};

mod store;

/// FalkorDB-backed [`crate::store::GraphStore`]. Holds the connection
/// pool (`Arc`-wrapped internally so cloning is cheap) and the target
/// graph name.
pub struct FalkorGraphStore {
    pub(crate) client: FalkorAsyncClient,
    pub(crate) graph_name: String,
}

impl FalkorGraphStore {
    /// Connect to a FalkorDB server (which speaks Redis on the wire) and
    /// pick a graph name. Creating a graph in FalkorDB happens
    /// implicitly on first write, so we do not issue a separate
    /// "create graph" call — the first `upsert_entity` lays down the
    /// schema.
    ///
    /// **Fail-fast:** the underlying `FalkorClientBuilder::build` opens
    /// a connection pool eagerly; a misconfigured URL surfaces here
    /// instead of on first query. No URL fragment is ever logged.
    pub async fn connect(url: &str, graph_name: &str) -> KbResult<Self> {
        let conn_info = url
            .try_into()
            .map_err(|e: falkordb::FalkorDBError| {
                KbError::Other(format!("falkordb url parse: {e}"))
            })?;
        let client = FalkorClientBuilder::new_async()
            .with_connection_info(conn_info)
            .build()
            .await
            .map_err(|e| KbError::Other(format!("falkordb connect: {e}")))?;
        Ok(Self {
            client,
            graph_name: graph_name.to_string(),
        })
    }
}

/// Escape a string literal for inline embedding in a Cypher query.
/// Replaces backslash with `\\` and single-quote with `\'` so the
/// surrounding `'...'` quotes parse correctly. Sufficient for the
/// strings we pass (entity ids, names, types) which originate from
/// our own code, but written defensively so a stray apostrophe in a
/// caller-supplied entity name doesn't produce a syntax error.
pub(crate) fn escape_cypher_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            other => out.push(other),
        }
    }
    out
}
