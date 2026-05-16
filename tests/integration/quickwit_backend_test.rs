//! Integration tests for the Quickwit-backed `LexicalStore` impl.
//!
//! `#[ignore]`-gated; require a running Quickwit REST server (provided
//! by the repo-root `docker-compose.dev.yml`). Bring it up via
//!
//! ```text
//! docker compose -f docker-compose.dev.yml up -d quickwit
//! cargo test --features quickwit-backend -- --ignored
//! ```
//!
//! Each test uses a UUID-suffixed index id so parallel runs don't share
//! state. We deliberately keep the search assertion narrow ("at least
//! one hit, content+score sane") because Quickwit's BM25 is opaque to
//! our crate and we just need parity-friendly hit shapes.

use uuid::Uuid;

use datavault::store::quickwit::QuickwitLexicalStore;
use datavault::store::LexicalStore;
use datavault::{ChunkId, DocumentId};

fn test_url() -> String {
    std::env::var("DATAVAULT_TEST_QUICKWIT_URL")
        .unwrap_or_else(|_| "http://localhost:7280".into())
}

fn unique_index(stem: &str) -> String {
    format!("rantai-qw-{stem}-{}", Uuid::new_v4().simple())
}

#[tokio::test]
#[ignore = "requires running Quickwit at DATAVAULT_TEST_QUICKWIT_URL"]
async fn quickwit_index_and_search_returns_hits() {
    let index = unique_index("search");
    let store = QuickwitLexicalStore::connect(&test_url(), &index)
        .await
        .expect("connect to Quickwit");

    let doc_id = DocumentId(format!("rantai_qw_doc_{}", Uuid::new_v4().simple()));
    let chunk = ChunkId(format!("{}_0", doc_id.0));
    store
        .index_chunk(&chunk, &doc_id, "uniquetokenxyzzy fox jumps over")
        .await
        .unwrap();
    store.commit().await.unwrap();

    let hits = store
        .bm25_search("uniquetokenxyzzy", 10)
        .await
        .unwrap();
    assert!(!hits.is_empty(), "expected at least one hit for the unique token");
    let top = &hits[0];
    assert_eq!(top.id.0, chunk.0, "hit id matches ingested chunk_id");
    assert_eq!(top.document_id.0, doc_id.0, "hit document_id round-trips");
    assert!(top.content.contains("uniquetokenxyzzy"));
}

#[tokio::test]
#[ignore = "requires running Quickwit at DATAVAULT_TEST_QUICKWIT_URL"]
async fn quickwit_score_is_positive() {
    let index = unique_index("score");
    let store = QuickwitLexicalStore::connect(&test_url(), &index)
        .await
        .expect("connect to Quickwit");
    let doc_id = DocumentId(format!("rantai_qw_score_{}", Uuid::new_v4().simple()));
    store
        .index_chunk(
            &ChunkId(format!("{}_0", doc_id.0)),
            &doc_id,
            "alpha beta gamma",
        )
        .await
        .unwrap();
    store.commit().await.unwrap();

    let hits = store.bm25_search("alpha", 5).await.unwrap();
    assert!(!hits.is_empty(), "expected a hit for 'alpha'");
    assert!(
        hits[0].score > 0.0,
        "quickwit BM25 scores must be positive (got {})",
        hits[0].score
    );
}

#[tokio::test]
#[ignore = "requires running Quickwit at DATAVAULT_TEST_QUICKWIT_URL"]
async fn quickwit_unindex_removes_chunk() {
    let index = unique_index("unidx");
    let store = QuickwitLexicalStore::connect(&test_url(), &index)
        .await
        .expect("connect to Quickwit");

    let doc_id = DocumentId(format!("rantai_qw_unidx_{}", Uuid::new_v4().simple()));
    let chunk = ChunkId(format!("{}_0", doc_id.0));
    store
        .index_chunk(&chunk, &doc_id, "deletionprobetokenabc")
        .await
        .unwrap();
    store.commit().await.unwrap();
    let pre = store
        .bm25_search("deletionprobetokenabc", 5)
        .await
        .unwrap();
    assert_eq!(pre.len(), 1, "chunk visible before unindex");

    store.unindex_chunk(&chunk).await.unwrap();
    // Quickwit's delete-task is async; the test fixture's
    // `commit_timeout_secs = 1` (set in ensure_index) lets the task
    // catch up quickly, but we still need to wait briefly + retry once.
    for _ in 0..5 {
        store.commit().await.unwrap();
        let post = store
            .bm25_search("deletionprobetokenabc", 5)
            .await
            .unwrap();
        if post.is_empty() {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    panic!("chunk still searchable after unindex + multiple commits");
}
