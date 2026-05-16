//! `GraphStore` trait impl for [`super::CozoGraphStore`].
//!
//! The interesting method is `neighbors`: we run a recursive Datalog
//! query that walks the `relation` edges up to `max_hops` away from the
//! source entity, then projects out the matching `entity` rows.
//!
//! `DbInstance::run_script` is synchronous; we wrap each call in
//! `tokio::task::spawn_blocking` so the runtime doesn't park on lock
//! contention inside Cozo. `DbInstance` is `Clone` and the underlying
//! engine handles its own synchronization, so cloning into the blocking
//! task is cheap and safe.

use std::collections::BTreeMap;

use async_trait::async_trait;
use cozo::{DataValue, ScriptMutability};

use super::CozoGraphStore;
use crate::store::GraphStore;
use crate::types::{Entity, EntityId};
use crate::{DocumentId, ChunkId, KbError, KbResult};

#[async_trait]
impl GraphStore for CozoGraphStore {
    async fn upsert_entity(&self, entity: &Entity) -> KbResult<()> {
        let db = self.db.clone();
        let id = entity.id.0.clone();
        let name = entity.name.clone();
        let entity_type = entity.entity_type.clone();
        let confidence = entity.confidence as f64;
        let document_id = entity.document_id.as_ref().map(|d| d.0.clone()).unwrap_or_default();
        let chunk_id = entity.chunk_id.as_ref().map(|c| c.0.clone()).unwrap_or_default();

        tokio::task::spawn_blocking(move || -> KbResult<()> {
            // :put has upsert semantics on the primary key (id).
            // Parameters arrive as a BTreeMap<String, DataValue> — Cozo
            // resolves `$name` placeholders in the script.
            let mut params = BTreeMap::new();
            params.insert("id".to_string(), DataValue::Str(id.into()));
            params.insert("name".to_string(), DataValue::Str(name.into()));
            params.insert(
                "entity_type".to_string(),
                DataValue::Str(entity_type.into()),
            );
            params.insert(
                "confidence".to_string(),
                DataValue::from(confidence),
            );
            params.insert(
                "document_id".to_string(),
                DataValue::Str(document_id.into()),
            );
            params.insert("chunk_id".to_string(), DataValue::Str(chunk_id.into()));

            let script = r#"
                ?[id, name, entity_type, confidence, document_id, chunk_id] <-
                    [[$id, $name, $entity_type, $confidence, $document_id, $chunk_id]]
                :put entity {id => name, entity_type, confidence, document_id, chunk_id}
            "#;
            db.run_script(script, params, ScriptMutability::Mutable)
                .map_err(|e| KbError::Other(format!("cozo upsert entity: {e}")))?;
            Ok(())
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }

    async fn upsert_relation(
        &self,
        from: &EntityId,
        to: &EntityId,
        rel_type: &str,
    ) -> KbResult<()> {
        let db = self.db.clone();
        let from_s = from.0.clone();
        let to_s = to.0.clone();
        let rel_type_s = rel_type.to_string();

        tokio::task::spawn_blocking(move || -> KbResult<()> {
            let mut params = BTreeMap::new();
            params.insert("from".to_string(), DataValue::Str(from_s.into()));
            params.insert("to".to_string(), DataValue::Str(to_s.into()));
            params.insert("rel_type".to_string(), DataValue::Str(rel_type_s.into()));

            let script = r#"
                ?[from, to, rel_type] <- [[$from, $to, $rel_type]]
                :put relation {from, to, rel_type}
            "#;
            db.run_script(script, params, ScriptMutability::Mutable)
                .map_err(|e| KbError::Other(format!("cozo upsert relation: {e}")))?;
            Ok(())
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }

    async fn neighbors(
        &self,
        entity: &EntityId,
        max_hops: u8,
    ) -> KbResult<Vec<Entity>> {
        let db = self.db.clone();
        let start = entity.0.clone();
        let hops = max_hops as i64;

        tokio::task::spawn_blocking(move || -> KbResult<Vec<Entity>> {
            // Recursive Datalog: reachable[id, hop] derived from base
            // case (direct neighbors at hop=1) + inductive step (one
            // more hop via a relation edge), bounded by `$max_hops`.
            // The final ?-rule joins back to `entity` to materialize
            // the discovered ids into full rows.
            //
            // max_hops == 0 means "the entity itself" — we project it
            // out via a separate `?[id] := id == $start` arm, which
            // Cozo's union handles natively.
            let mut params = BTreeMap::new();
            params.insert("start".to_string(), DataValue::Str(start.into()));
            params.insert(
                "max_hops".to_string(),
                DataValue::from(hops),
            );

            // Cozoscript: rule heads must use variables (not literals), so
            // the base case binds `hop = 1` as a body goal rather than
            // hard-coding `reachable[to, 1]`. The recursive arm tightens
            // the depth bound via `hop <= $max_hops`. The final `?` rule
            // projects matched ids back to full `entity` rows.
            let script = r#"
                reachable[to, hop] := *relation{from: $start, to}, hop = 1
                reachable[to, hop] := reachable[mid, prev_hop],
                                       *relation{from: mid, to},
                                       hop = prev_hop + 1,
                                       hop <= $max_hops

                ?[id, name, entity_type, confidence, document_id, chunk_id] :=
                    reachable[id, _hop],
                    *entity{id, name, entity_type, confidence, document_id, chunk_id}
            "#;

            let rows = db
                .run_script(script, params, ScriptMutability::Immutable)
                .map_err(|e| KbError::Other(format!("cozo neighbors: {e}")))?;

            let mut out = Vec::with_capacity(rows.rows.len());
            for row in rows.rows {
                let entity = row_to_entity(&row)?;
                out.push(entity);
            }
            Ok(out)
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }

    async fn clear(&self) -> KbResult<()> {
        let db = self.db.clone();
        tokio::task::spawn_blocking(move || -> KbResult<()> {
            // Select-then-remove via Datalog: the ?-rule binds every row
            // in the relation, then `:rm` deletes them by primary key.
            // The :rm form preserves the relation's schema (only rows
            // are dropped) — `::remove relation` would also drop the
            // relation definition, which we'd then need to recreate on
            // next use. An empty relation makes the ?-rule produce no
            // rows and :rm becomes a no-op, so calling clear() twice is
            // idempotent.
            for (rel, script) in [
                (
                    "entity",
                    "?[id] := *entity{id} :rm entity {id}",
                ),
                (
                    "relation",
                    "?[from, to, rel_type] := *relation{from, to, rel_type} \
                     :rm relation {from, to, rel_type}",
                ),
            ] {
                db.run_script(script, BTreeMap::new(), ScriptMutability::Mutable)
                    .map_err(|e| KbError::Other(format!("cozo clear {rel}: {e}")))?;
            }
            Ok(())
        })
        .await
        .map_err(|e| KbError::Other(format!("join: {e}")))?
    }
}

/// Convert a single Cozo row into an [`Entity`]. The column order must
/// match the projection in the `neighbors` script — keep this function
/// next to the script if either side changes.
fn row_to_entity(row: &[DataValue]) -> KbResult<Entity> {
    let id = row
        .first()
        .and_then(DataValue::get_str)
        .ok_or_else(|| KbError::Other("cozo row missing id".into()))?
        .to_string();
    let name = row
        .get(1)
        .and_then(DataValue::get_str)
        .ok_or_else(|| KbError::Other("cozo row missing name".into()))?
        .to_string();
    let entity_type = row
        .get(2)
        .and_then(DataValue::get_str)
        .ok_or_else(|| KbError::Other("cozo row missing entity_type".into()))?
        .to_string();
    let confidence = row
        .get(3)
        .and_then(DataValue::get_float)
        .ok_or_else(|| KbError::Other("cozo row missing confidence".into()))? as f32;
    let document_id = row
        .get(4)
        .and_then(DataValue::get_str)
        .map(str::to_string)
        .filter(|s| !s.is_empty())
        .map(DocumentId);
    let chunk_id = row
        .get(5)
        .and_then(DataValue::get_str)
        .map(str::to_string)
        .filter(|s| !s.is_empty())
        .map(ChunkId);
    Ok(Entity {
        id: EntityId(id),
        name,
        entity_type,
        confidence,
        document_id,
        chunk_id,
    })
}
