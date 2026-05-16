//! Integration tests for the FalkorDB-backed `GraphStore` impl.
//!
//! `#[ignore]`-gated; require a running FalkorDB (Redis-protocol)
//! server. Bring it up via the repo-root `docker-compose.dev.yml`:
//!
//! ```text
//! docker compose -f docker-compose.dev.yml up -d falkordb
//! cargo test --features falkordb-backend -- --ignored
//! ```
//!
//! Each test uses a UUID-suffixed graph name so parallel runs are
//! isolated. We never call `clear()` cross-test — graph isolation is
//! enough.

use uuid::Uuid;

use datavault::store::falkordb::FalkorGraphStore;
use datavault::store::GraphStore;
use datavault::types::{Entity, EntityId};
use datavault::{ChunkId, DocumentId};

fn test_url() -> String {
    std::env::var("DATAVAULT_TEST_FALKORDB_URL")
        .unwrap_or_else(|_| "redis://localhost:6379".into())
}

fn unique_graph(stem: &str) -> String {
    format!("rantai_falkor_{stem}_{}", Uuid::new_v4().simple())
}

fn ent(id: &str, name: &str) -> Entity {
    Entity {
        id: EntityId(id.into()),
        name: name.into(),
        entity_type: "Person".into(),
        confidence: 0.85,
        document_id: Some(DocumentId(format!("doc_for_{id}"))),
        chunk_id: Some(ChunkId(format!("chunk_for_{id}"))),
    }
}

async fn connect(stem: &str) -> FalkorGraphStore {
    FalkorGraphStore::connect(&test_url(), &unique_graph(stem))
        .await
        .expect("connect to FalkorDB")
}

#[tokio::test]
#[ignore = "requires running FalkorDB at DATAVAULT_TEST_FALKORDB_URL"]
async fn falkordb_upsert_and_get_entity_roundtrip() {
    let store = connect("rt").await;
    let a = ent("A", "Alice");
    store.upsert_entity(&a).await.unwrap();
    // Self-link A → A so neighbors(A, 1) reaches A (mirrors the Cozo
    // test approach — graph DBs typically don't return source-as-
    // neighbor by default).
    store.upsert_relation(&a.id, &a.id, "self").await.unwrap();

    let n = store.neighbors(&a.id, 1).await.unwrap();
    let found = n
        .iter()
        .find(|e| e.id.0 == "A")
        .expect("A reachable via self-link");
    assert_eq!(found.name, "Alice");
    assert_eq!(found.entity_type, "Person");
    assert!((found.confidence - 0.85).abs() < 1e-3);
    assert_eq!(found.document_id.as_ref().unwrap().0, "doc_for_A");
    assert_eq!(found.chunk_id.as_ref().unwrap().0, "chunk_for_A");
}

#[tokio::test]
#[ignore = "requires running FalkorDB at DATAVAULT_TEST_FALKORDB_URL"]
async fn falkordb_upsert_relation_then_neighbors_finds_target() {
    let store = connect("rel").await;
    let a = ent("A", "Alice");
    let b = ent("B", "Bob");
    store.upsert_entity(&a).await.unwrap();
    store.upsert_entity(&b).await.unwrap();
    store.upsert_relation(&a.id, &b.id, "knows").await.unwrap();

    let n = store.neighbors(&a.id, 1).await.unwrap();
    let ids: Vec<String> = n.iter().map(|e| e.id.0.clone()).collect();
    assert!(
        ids.contains(&"B".to_string()),
        "B reachable from A in 1 hop (got {ids:?})"
    );
}

#[tokio::test]
#[ignore = "requires running FalkorDB at DATAVAULT_TEST_FALKORDB_URL"]
async fn falkordb_neighbors_respects_max_hops() {
    let store = connect("hops").await;
    // Chain A -> B -> C -> D. neighbors(A, 2) reaches B + C but NOT D.
    // neighbors(A, 3) reaches all three.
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
    let ids2: std::collections::HashSet<String> =
        two.iter().map(|e| e.id.0.clone()).collect();
    assert!(ids2.contains("B"), "B reachable at hop 1");
    assert!(ids2.contains("C"), "C reachable at hop 2");
    assert!(
        !ids2.contains("D"),
        "D must NOT be reachable in 2 hops (got {ids2:?})"
    );

    let three = store.neighbors(&EntityId("A".into()), 3).await.unwrap();
    let ids3: std::collections::HashSet<String> =
        three.iter().map(|e| e.id.0.clone()).collect();
    assert!(ids3.contains("D"), "D reachable at hop 3");
}

#[tokio::test]
#[ignore = "requires running FalkorDB at DATAVAULT_TEST_FALKORDB_URL"]
async fn falkordb_clear_removes_all() {
    let store = connect("clear").await;
    let a = ent("A", "Alice");
    let b = ent("B", "Bob");
    store.upsert_entity(&a).await.unwrap();
    store.upsert_entity(&b).await.unwrap();
    store.upsert_relation(&a.id, &b.id, "knows").await.unwrap();

    let pre = store.neighbors(&a.id, 1).await.unwrap();
    assert!(pre.iter().any(|e| e.id.0 == "B"));

    store.clear().await.unwrap();

    let post = store.neighbors(&a.id, 1).await.unwrap();
    assert!(
        post.is_empty(),
        "clear must drop every entity + relation (got {post:?})"
    );
}
