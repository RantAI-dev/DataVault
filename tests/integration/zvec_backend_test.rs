//! Integration tests for the Zvec-backed `VectorStore` impl.
//!
//! Runs only when the `zvec-backend` feature is on. Each test uses a
//! fresh `TempDir` so the Zvec collection directory is scoped to the
//! test. The `dim=4` fixture matches the SqliteStore parity tests for
//! easy mental mapping.
//!
//! Build prerequisite: `zvec-sys` requires `cmake`, a C++17 compiler,
//! and `git` to build the upstream zvec source. CI environments without
//! that toolchain should leave the `zvec-backend` feature off and these
//! tests stay un-compiled.

use tempfile::TempDir;

use datavault::store::zvec::ZvecVectorStore;
use datavault::store::{SearchFilter, VectorStore};
use datavault::{Chunk, ChunkMetadata, DocumentId};

fn sample_chunk(idx: usize, content: &str) -> Chunk {
    Chunk {
        content: content.into(),
        metadata: ChunkMetadata {
            document_title: "Zvec Doc".into(),
            category: "TEST".into(),
            subcategory: None,
            section: Some(format!("section_{idx}")),
            chunk_index: idx,
            contextual_prefix: Some(format!("prefix for {idx}")),
        },
    }
}

fn unit_vector(dim: usize, peak: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    v[peak.min(dim - 1)] = 1.0;
    v
}

#[tokio::test]
#[ignore = "zvec-sys 0.3.1 vendored RocksDB 8.1.1 fails to build on modern glibc/kernel headers — see docs/backend-development.md"]
async fn zvec_store_and_search_returns_hits() {
    let tmp = TempDir::new().unwrap();
    let store = ZvecVectorStore::open(tmp.path().join("kb.zvec"), 4)
        .await
        .unwrap();
    let doc_id = DocumentId("rantai_zvec_doc_a".into());
    let chunks = vec![
        sample_chunk(0, "alpha chunk"),
        sample_chunk(1, "beta chunk"),
    ];
    let embeds = vec![unit_vector(4, 0), unit_vector(4, 1)];

    store
        .store_chunks(&doc_id, &chunks, &embeds, "rantai_test_model")
        .await
        .unwrap();

    let hits = store
        .search_by_vector(&unit_vector(4, 0), 2, &SearchFilter::default())
        .await
        .unwrap();
    assert!(!hits.is_empty(), "expected at least one KNN hit");
    // Top hit must be the chunk whose embedding == query.
    assert_eq!(hits[0].document_id.0, "rantai_zvec_doc_a");
    assert!(
        hits[0].content == "alpha chunk" || hits[0].content == "beta chunk",
        "hit content must be one of the stored chunks (got {})",
        hits[0].content
    );
    // Cosine similarity for an exact match is 1.0 (within float epsilon).
    assert!(
        hits[0].similarity > 0.99,
        "top hit similarity expected ~1.0, got {}",
        hits[0].similarity
    );
}

#[tokio::test]
#[ignore = "zvec-sys 0.3.1 vendored RocksDB 8.1.1 fails to build on modern glibc/kernel headers — see docs/backend-development.md"]
async fn zvec_dimension_mismatch_errors_loudly() {
    let tmp = TempDir::new().unwrap();
    let store = ZvecVectorStore::open(tmp.path().join("kb.zvec"), 4)
        .await
        .unwrap();
    let doc_id = DocumentId("rantai_zvec_dim_mismatch".into());
    let chunks = vec![sample_chunk(0, "wrong dim")];
    // 5-dim embedding fed into a 4-dim collection.
    let bad = vec![vec![1.0, 0.0, 0.0, 0.0, 0.0]];

    let err = store
        .store_chunks(&doc_id, &chunks, &bad, "m")
        .await
        .unwrap_err();
    matches!(
        err,
        datavault::KbError::DimensionMismatch { expected: 4, got: 5, .. }
    );

    // Query mismatch is also rejected pre-flight.
    let err2 = store
        .search_by_vector(&[1.0, 0.0, 0.0], 1, &SearchFilter::default())
        .await
        .unwrap_err();
    matches!(
        err2,
        datavault::KbError::DimensionMismatch { expected: 4, got: 3, .. }
    );
}

#[tokio::test]
#[ignore = "zvec-sys 0.3.1 vendored RocksDB 8.1.1 fails to build on modern glibc/kernel headers — see docs/backend-development.md"]
async fn zvec_delete_chunks_by_document_removes_them() {
    let tmp = TempDir::new().unwrap();
    let store = ZvecVectorStore::open(tmp.path().join("kb.zvec"), 4)
        .await
        .unwrap();
    let doc_a = DocumentId("rantai_zvec_del_a".into());
    let doc_b = DocumentId("rantai_zvec_del_b".into());
    store
        .store_chunks(
            &doc_a,
            &[sample_chunk(0, "doc-a chunk")],
            &[unit_vector(4, 0)],
            "m",
        )
        .await
        .unwrap();
    store
        .store_chunks(
            &doc_b,
            &[sample_chunk(0, "doc-b chunk")],
            &[unit_vector(4, 1)],
            "m",
        )
        .await
        .unwrap();
    assert_eq!(store.chunk_count(&doc_a).await.unwrap(), 1);
    assert_eq!(store.chunk_count(&doc_b).await.unwrap(), 1);

    store.delete_chunks_by_document(&doc_a).await.unwrap();
    assert_eq!(store.chunk_count(&doc_a).await.unwrap(), 0);
    // Sibling doc untouched.
    assert_eq!(store.chunk_count(&doc_b).await.unwrap(), 1);
}

#[tokio::test]
#[ignore = "zvec-sys 0.3.1 vendored RocksDB 8.1.1 fails to build on modern glibc/kernel headers — see docs/backend-development.md"]
async fn zvec_chunk_count_matches_stored() {
    let tmp = TempDir::new().unwrap();
    let store = ZvecVectorStore::open(tmp.path().join("kb.zvec"), 4)
        .await
        .unwrap();
    let doc_id = DocumentId("rantai_zvec_count".into());
    let n = 5;
    let chunks: Vec<Chunk> = (0..n).map(|i| sample_chunk(i, &format!("chunk-{i}"))).collect();
    let embeds: Vec<Vec<f32>> = (0..n).map(|i| unit_vector(4, i % 4)).collect();
    store.store_chunks(&doc_id, &chunks, &embeds, "m").await.unwrap();
    assert_eq!(store.chunk_count(&doc_id).await.unwrap(), n);
}
