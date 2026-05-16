//! Integration tests for the Cozo-backed `GraphStore` impl.
//!
//! Runs only when the `cozo-backend` feature is on. v0.2 uses Cozo's
//! always-available `mem` engine (see `src/store/cozo/mod.rs` for the
//! storage-feature caveat), so persistence isn't exercised — every test
//! gets a fresh in-memory store via `open_in_mem`.

use datavault::store::cozo::CozoGraphStore;
use datavault::store::GraphStore;
use datavault::types::{Entity, EntityId};
use datavault::{ChunkId, DocumentId};

fn ent(id: &str, name: &str) -> Entity {
    Entity {
        id: EntityId(id.into()),
        name: name.into(),
        entity_type: "Person".into(),
        confidence: 0.9,
        document_id: Some(DocumentId(format!("doc_for_{id}"))),
        chunk_id: Some(ChunkId(format!("chunk_for_{id}"))),
    }
}

#[tokio::test]
async fn cozo_upsert_and_get_entity_roundtrip() {
    let store = CozoGraphStore::open_in_mem().unwrap();
    let a = ent("A", "Alice");
    store.upsert_entity(&a).await.unwrap();
    // Self-link A → A so neighbors(A, 1) returns A. Cozo `neighbors`
    // does not return the source entity by default (relation walks),
    // which mirrors most graph-DB conventions.
    store
        .upsert_relation(&a.id, &a.id, "self")
        .await
        .unwrap();

    let neighbors = store.neighbors(&a.id, 1).await.unwrap();
    let found = neighbors.iter().find(|e| e.id.0 == "A").expect("A in neighbors via self-link");
    assert_eq!(found.name, "Alice");
    assert_eq!(found.entity_type, "Person");
    assert!((found.confidence - 0.9).abs() < 1e-3);
    assert_eq!(found.document_id.as_ref().unwrap().0, "doc_for_A");
    assert_eq!(found.chunk_id.as_ref().unwrap().0, "chunk_for_A");
}

#[tokio::test]
async fn cozo_upsert_relation_then_neighbors_finds_target() {
    let store = CozoGraphStore::open_in_mem().unwrap();
    let a = ent("A", "Alice");
    let b = ent("B", "Bob");
    store.upsert_entity(&a).await.unwrap();
    store.upsert_entity(&b).await.unwrap();
    store
        .upsert_relation(&a.id, &b.id, "knows")
        .await
        .unwrap();

    let n = store.neighbors(&a.id, 1).await.unwrap();
    let ids: Vec<String> = n.iter().map(|e| e.id.0.clone()).collect();
    assert!(ids.contains(&"B".to_string()), "B should be reachable from A in 1 hop (got {ids:?})");
}

#[tokio::test]
async fn cozo_neighbors_respects_max_hops() {
    // Build chain A -> B -> C -> D. neighbors(A, 2) should reach B and
    // C but NOT D. neighbors(A, 3) should reach all three.
    let store = CozoGraphStore::open_in_mem().unwrap();
    for id in ["A", "B", "C", "D"] {
        store.upsert_entity(&ent(id, id)).await.unwrap();
    }
    store
        .upsert_relation(&EntityId("A".into()), &EntityId("B".into()), "next")
        .await
        .unwrap();
    store
        .upsert_relation(&EntityId("B".into()), &EntityId("C".into()), "next")
        .await
        .unwrap();
    store
        .upsert_relation(&EntityId("C".into()), &EntityId("D".into()), "next")
        .await
        .unwrap();

    let two = store.neighbors(&EntityId("A".into()), 2).await.unwrap();
    let ids2: std::collections::HashSet<String> = two.iter().map(|e| e.id.0.clone()).collect();
    assert!(ids2.contains("B"), "B reachable at hop 1");
    assert!(ids2.contains("C"), "C reachable at hop 2");
    assert!(!ids2.contains("D"), "D must NOT be reachable in 2 hops (got {ids2:?})");

    let three = store.neighbors(&EntityId("A".into()), 3).await.unwrap();
    let ids3: std::collections::HashSet<String> = three.iter().map(|e| e.id.0.clone()).collect();
    assert!(ids3.contains("D"), "D reachable at hop 3");
}

#[tokio::test]
async fn cozo_clear_removes_all() {
    let store = CozoGraphStore::open_in_mem().unwrap();
    let a = ent("A", "Alice");
    let b = ent("B", "Bob");
    store.upsert_entity(&a).await.unwrap();
    store.upsert_entity(&b).await.unwrap();
    store
        .upsert_relation(&a.id, &b.id, "knows")
        .await
        .unwrap();
    // Sanity: B is reachable before clear.
    let pre = store.neighbors(&a.id, 1).await.unwrap();
    assert!(pre.iter().any(|e| e.id.0 == "B"));

    store.clear().await.unwrap();

    let post = store.neighbors(&a.id, 1).await.unwrap();
    assert!(post.is_empty(), "clear must drop every entity + relation (got {post:?})");
}
