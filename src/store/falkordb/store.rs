//! `GraphStore` trait impl for [`super::FalkorGraphStore`].
//!
//! Each method issues a single Cypher query via `GRAPH.QUERY` (or
//! `GRAPH.RO_QUERY` for `neighbors`). Queries are built in Rust with
//! `escape_cypher_str` on every string parameter — `falkordb`'s
//! `with_params` inlines values without escaping, so building the
//! query body manually is the safer path.
//!
//! ## neighbors
//!
//! FalkorDB doesn't accept a parameter in the variable-length pattern
//! position (`[*1..$hops]` fails), so we substitute the literal hop
//! count into the query string. The hop count is an `i64` derived from
//! a `u8` so injection is impossible.

use async_trait::async_trait;
use falkordb::FalkorValue;

use super::{escape_cypher_str, FalkorGraphStore};
use crate::store::GraphStore;
use crate::types::{Entity, EntityId};
use crate::{ChunkId, DocumentId, KbError, KbResult};

/// Build the Cypher fragment that sets entity properties on `MERGE`.
/// Pulled out so `upsert_entity` and the property-set test paths share
/// the same property list — drift would mean readback failing silently.
fn set_entity_props_clause(e: &Entity) -> String {
    let doc = e
        .document_id
        .as_ref()
        .map(|d| d.0.as_str())
        .unwrap_or("");
    let chunk = e.chunk_id.as_ref().map(|c| c.0.as_str()).unwrap_or("");
    format!(
        "e.name = '{name}', e.type = '{etype}', e.confidence = {conf}, \
         e.document_id = '{doc}', e.chunk_id = '{chunk}'",
        name = escape_cypher_str(&e.name),
        etype = escape_cypher_str(&e.entity_type),
        conf = e.confidence as f64,
        doc = escape_cypher_str(doc),
        chunk = escape_cypher_str(chunk),
    )
}

/// Extract a string property from a FalkorDB node-properties map.
/// Returns `None` if missing or non-string — caller decides whether
/// that's an error.
fn map_string(map: &std::collections::HashMap<String, FalkorValue>, key: &str) -> Option<String> {
    map.get(key).and_then(|v| v.as_string()).cloned()
}

/// Extract an f64 property and cast to f32. Returns 0.0 if missing —
/// keeps the parser permissive against pre-Phase-3 data that may not
/// have a confidence column yet.
fn map_f32(map: &std::collections::HashMap<String, FalkorValue>, key: &str) -> f32 {
    map.get(key).and_then(FalkorValue::to_f64).unwrap_or(0.0) as f32
}

#[async_trait]
impl GraphStore for FalkorGraphStore {
    async fn upsert_entity(&self, entity: &Entity) -> KbResult<()> {
        let query = format!(
            "MERGE (e:Entity {{id: '{id}'}}) SET {props}",
            id = escape_cypher_str(&entity.id.0),
            props = set_entity_props_clause(entity),
        );
        let mut graph = self.client.select_graph(&self.graph_name);
        graph
            .query(&query)
            .execute()
            .await
            .map_err(|e| KbError::Other(format!("falkordb upsert entity: {e}")))?;
        Ok(())
    }

    async fn upsert_relation(
        &self,
        from: &EntityId,
        to: &EntityId,
        rel_type: &str,
    ) -> KbResult<()> {
        // Use a fixed :RELATION edge label with a `type` property
        // carrying the caller-supplied rel_type. FalkorDB does not
        // support parameterized relationship labels (Neo4j needs APOC
        // for that too), and a static label keeps the schema simple
        // for the `neighbors` walk.
        //
        // MERGE on the source/dest nodes ensures the edge can be added
        // even if upsert_entity hasn't been called for them yet —
        // matches the Cozo impl's behavior.
        let query = format!(
            "MERGE (a:Entity {{id: '{from}'}}) \
             MERGE (b:Entity {{id: '{to}'}}) \
             MERGE (a)-[r:RELATION {{type: '{rtype}'}}]->(b)",
            from = escape_cypher_str(&from.0),
            to = escape_cypher_str(&to.0),
            rtype = escape_cypher_str(rel_type),
        );
        let mut graph = self.client.select_graph(&self.graph_name);
        graph
            .query(&query)
            .execute()
            .await
            .map_err(|e| KbError::Other(format!("falkordb upsert relation: {e}")))?;
        Ok(())
    }

    async fn neighbors(
        &self,
        entity: &EntityId,
        max_hops: u8,
    ) -> KbResult<Vec<Entity>> {
        // Variable-length traversal up to max_hops. We project the
        // matched neighbor entity's properties directly — keeps the
        // result-set parser straightforward (one row = one Entity).
        // DISTINCT prevents duplicate rows when multiple paths land on
        // the same neighbor.
        let hops = max_hops as i64;
        if hops == 0 {
            return Ok(Vec::new());
        }
        let query = format!(
            "MATCH (start:Entity {{id: '{id}'}})-[:RELATION*1..{hops}]->(neighbor:Entity) \
             RETURN DISTINCT \
                neighbor.id AS id, \
                neighbor.name AS name, \
                neighbor.type AS type, \
                neighbor.confidence AS confidence, \
                neighbor.document_id AS document_id, \
                neighbor.chunk_id AS chunk_id",
            id = escape_cypher_str(&entity.0),
        );
        let mut graph = self.client.select_graph(&self.graph_name);
        let result = graph
            .ro_query(&query)
            .execute()
            .await
            .map_err(|e| KbError::Other(format!("falkordb neighbors: {e}")))?;

        let mut out = Vec::new();
        // LazyResultSet yields one Vec<FalkorValue> per row, columns
        // ordered as in the RETURN clause.
        for row in result.data {
            if row.len() < 6 {
                return Err(KbError::Other(format!(
                    "falkordb neighbors row underflow: got {} columns",
                    row.len()
                )));
            }
            let id = row[0]
                .as_string()
                .cloned()
                .ok_or_else(|| KbError::Other("neighbor.id not a string".into()))?;
            let name = row[1].as_string().cloned().unwrap_or_default();
            let etype = row[2].as_string().cloned().unwrap_or_default();
            let confidence = row[3].to_f64().unwrap_or(0.0) as f32;
            let document_id = row[4]
                .as_string()
                .cloned()
                .filter(|s| !s.is_empty())
                .map(DocumentId);
            let chunk_id = row[5]
                .as_string()
                .cloned()
                .filter(|s| !s.is_empty())
                .map(ChunkId);
            out.push(Entity {
                id: EntityId(id),
                name,
                entity_type: etype,
                confidence,
                document_id,
                chunk_id,
            });
        }
        Ok(out)
    }

    async fn clear(&self) -> KbResult<()> {
        // DETACH DELETE removes nodes + every incident edge in one
        // statement. Re-running on an empty graph is a no-op.
        let mut graph = self.client.select_graph(&self.graph_name);
        graph
            .query("MATCH (n) DETACH DELETE n")
            .execute()
            .await
            .map_err(|e| KbError::Other(format!("falkordb clear: {e}")))?;
        Ok(())
    }
}

// `map_string` / `map_f32` are kept around for the Map-returning code
// path some future query may use (e.g. `properties(neighbor)`); silence
// the dead-code warning until then. They live next to the row parser
// so they don't get garbage-collected by a future refactor.
#[allow(dead_code)]
fn _keep_alive() {
    let _ = map_string;
    let _ = map_f32;
}
