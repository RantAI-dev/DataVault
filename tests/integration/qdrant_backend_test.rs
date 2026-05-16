//! Integration tests for the Qdrant-backed `VectorStore` impl.
//!
//! Every test is `#[ignore]`-gated because they require a running Qdrant
//! gRPC server (provided by the repo-root `docker-compose.dev.yml`).
//! Bring the service up via `docker compose -f docker-compose.dev.yml
//! up -d qdrant` and run with:
//!
//! ```text
//! cargo test --features qdrant-backend -- --ignored
//! ```
//!
//! Each test creates a UUID-suffixed collection so concurrent test runs
//! don't share state. We don't tear down between tests — Qdrant docker
//! volume is ephemeral in the dev compose, and per-test collection
//! isolation is sufficient for the parity assertions we make.

use uuid::Uuid;

use datavault::store::qdrant::QdrantVectorStore;
use datavault::store::{SearchFilter, VectorStore};
use datavault::{Chunk, ChunkMetadata, DocumentId};

fn test_url() -> String {
    std::env::var("DATAVAULT_TEST_QDRANT_URL").unwrap_or_else(|_| "http://localhost:6334".into())
}

fn unique_collection(stem: &str) -> String {
    format!("rantai_qdrant_{stem}_{}", Uuid::new_v4().simple())
}

fn chunk(idx: usize, content: &str) -> Chunk {
    Chunk {
        content: content.into(),
        metadata: ChunkMetadata {
            document_title: "Q Doc".into(),
            category: "TEST".into(),
            subcategory: None,
            section: Some(format!("section_{idx}")),
            chunk_index: idx,
            contextual_prefix: Some(format!("prefix_{idx}")),
        },
    }
}

fn vec4(scale: f32) -> Vec<f32> {
    vec![scale, scale, scale, scale]
}

#[tokio::test]
#[ignore = "requires running Qdrant at DATAVAULT_TEST_QDRANT_URL"]
async fn qdrant_store_and_search_returns_hits() {
    let collection = unique_collection("store_search");
    let store = QdrantVectorStore::connect(&test_url(), &collection, 4)
        .await
        .expect("connect to Qdrant");

    let doc_id = DocumentId(format!("rantai_qdoc_{}", Uuid::new_v4().simple()));
    let chunks = vec![chunk(0, "alpha quick brown fox"), chunk(1, "lazy beta dog")];
    // Distinct vectors so cosine distance discriminates between them.
    let embeddings = vec![vec4(1.0), vec![0.1, 0.0, 0.0, 0.0]];
    store
        .store_chunks(&doc_id, &chunks, &embeddings, "test-model")
        .await
        .unwrap();

    // Query close to embeddings[0] — that chunk should win.
    let hits = store
        .search_by_vector(&vec4(1.0), 5, &SearchFilter::default())
        .await
        .unwrap();
    assert!(!hits.is_empty(), "expected at least one hit");
    assert_eq!(
        hits[0].document_id.0, doc_id.0,
        "top hit must carry the writer's document_id"
    );
    assert!(hits[0].similarity > 0.0, "cosine score positive");
    assert!(
        hits[0].content.contains("alpha"),
        "top hit is the chunk closest to the query vector (got content {:?})",
        hits[0].content
    );
}

#[tokio::test]
#[ignore = "requires running Qdrant at DATAVAULT_TEST_QDRANT_URL"]
async fn qdrant_dimension_mismatch_errors() {
    let collection = unique_collection("dim");
    let store = QdrantVectorStore::connect(&test_url(), &collection, 4)
        .await
        .expect("connect to Qdrant");
    let doc_id = DocumentId(format!("rantai_qdoc_{}", Uuid::new_v4().simple()));
    let chunks = vec![chunk(0, "wrong dim")];
    // Vector is 3-dimensional, collection expects 4 — must fail at the
    // store_chunks boundary BEFORE the request hits Qdrant.
    let embeddings = [vec![1.0, 2.0, 3.0]];
    let err = store
        .store_chunks(&doc_id, &chunks, &embeddings, "test-model")
        .await
        .unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("dimension mismatch"),
        "expected dim-mismatch error, got: {msg}"
    );
}

#[tokio::test]
#[ignore = "requires running Qdrant at DATAVAULT_TEST_QDRANT_URL"]
async fn qdrant_delete_chunks_by_document_removes_them() {
    let collection = unique_collection("del");
    let store = QdrantVectorStore::connect(&test_url(), &collection, 4)
        .await
        .expect("connect to Qdrant");

    let doc_a = DocumentId(format!("rantai_qdoc_a_{}", Uuid::new_v4().simple()));
    let doc_b = DocumentId(format!("rantai_qdoc_b_{}", Uuid::new_v4().simple()));
    let chunks = vec![chunk(0, "doc-a body"), chunk(1, "doc-a tail")];
    let embeddings = [vec4(1.0), vec4(0.9)];
    store
        .store_chunks(&doc_a, &chunks, &embeddings, "m1")
        .await
        .unwrap();
    let chunks_b = [chunk(0, "doc-b body")];
    let embeddings_b = [vec4(0.5)];
    store
        .store_chunks(&doc_b, &chunks_b, &embeddings_b, "m1")
        .await
        .unwrap();
    assert_eq!(store.chunk_count(&doc_a).await.unwrap(), 2);
    assert_eq!(store.chunk_count(&doc_b).await.unwrap(), 1);

    store.delete_chunks_by_document(&doc_a).await.unwrap();
    assert_eq!(
        store.chunk_count(&doc_a).await.unwrap(),
        0,
        "doc_a must be empty after delete"
    );
    assert_eq!(
        store.chunk_count(&doc_b).await.unwrap(),
        1,
        "doc_b must be untouched by doc_a deletion"
    );
}

#[tokio::test]
#[ignore = "requires running Qdrant at DATAVAULT_TEST_QDRANT_URL"]
async fn qdrant_search_respects_document_ids_filter() {
    let collection = unique_collection("filter");
    let store = QdrantVectorStore::connect(&test_url(), &collection, 4)
        .await
        .expect("connect to Qdrant");

    let doc_a = DocumentId(format!("rantai_fdoc_a_{}", Uuid::new_v4().simple()));
    let doc_b = DocumentId(format!("rantai_fdoc_b_{}", Uuid::new_v4().simple()));
    // Same vector in both docs — without the filter, the search would
    // return both at near-identical scores. The filter must restrict.
    let chunks = [chunk(0, "alpha")];
    let embeddings = [vec4(1.0)];
    store
        .store_chunks(&doc_a, &chunks, &embeddings, "m1")
        .await
        .unwrap();
    store
        .store_chunks(&doc_b, &chunks, &embeddings, "m1")
        .await
        .unwrap();

    let filter = SearchFilter {
        document_ids: Some(vec![doc_a.clone()]),
        ..Default::default()
    };
    let hits = store
        .search_by_vector(&vec4(1.0), 5, &filter)
        .await
        .unwrap();
    assert!(
        !hits.is_empty(),
        "filtered search must return at least one hit"
    );
    for h in &hits {
        assert_eq!(
            h.document_id.0, doc_a.0,
            "filter must restrict to doc_a only"
        );
    }
}

#[tokio::test]
#[ignore = "requires running Qdrant at DATAVAULT_TEST_QDRANT_URL"]
async fn qdrant_chunk_count_returns_correct_count() {
    let collection = unique_collection("cc");
    let store = QdrantVectorStore::connect(&test_url(), &collection, 4)
        .await
        .expect("connect to Qdrant");

    let doc = DocumentId(format!("rantai_ccdoc_{}", Uuid::new_v4().simple()));
    let chunks = vec![chunk(0, "one"), chunk(1, "two"), chunk(2, "three")];
    let embeddings = vec![vec4(1.0), vec4(0.5), vec4(0.25)];
    store
        .store_chunks(&doc, &chunks, &embeddings, "m1")
        .await
        .unwrap();

    let n = store.chunk_count(&doc).await.unwrap();
    assert_eq!(n, 3, "chunk_count returns exact count of stored chunks");

    let missing = DocumentId(format!("rantai_missing_{}", Uuid::new_v4().simple()));
    assert_eq!(
        store.chunk_count(&missing).await.unwrap(),
        0,
        "chunk_count for unknown doc must be 0"
    );
}
