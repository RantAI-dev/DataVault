//! Integration tests for the LanceDB-backed `VectorStore` impl.
//!
//! Runs only when the `lancedb-backend` feature is on. Each test uses a
//! fresh `TempDir` so the Lance dataset is isolated to the test. The
//! `dim=4` fixture matches the SqliteStore + Zvec parity tests for easy
//! mental mapping.
//!
//! Build prerequisite: none beyond a standard Rust toolchain. LanceDB
//! and its transitive deps (Arrow, DataFusion, lance) are pure-Rust.

use tempfile::TempDir;

use datavault::store::lancedb::LanceDbVectorStore;
use datavault::store::{SearchFilter, VectorStore};
use datavault::{Chunk, ChunkId, ChunkMetadata, DocumentId};

fn sample_chunk(idx: usize, content: &str) -> Chunk {
    Chunk {
        content: content.into(),
        metadata: ChunkMetadata {
            document_title: "LanceDB Doc".into(),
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
async fn lancedb_store_and_search_returns_hits() {
    let tmp = TempDir::new().unwrap();
    let store = LanceDbVectorStore::open(tmp.path().join("kb.lance"), 4)
        .await
        .unwrap();
    let doc_id = DocumentId("rantai_lancedb_doc_a".into());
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
    assert_eq!(hits[0].document_id.0, "rantai_lancedb_doc_a");
    assert_eq!(hits[0].content, "alpha chunk");
    // Cosine similarity for an exact match is 1.0 (within float epsilon).
    assert!(
        hits[0].similarity > 0.99,
        "top hit similarity expected ~1.0, got {}",
        hits[0].similarity
    );
    // Section + contextual_prefix round-tripped from ChunkMetadata.
    assert_eq!(hits[0].section.as_deref(), Some("section_0"));
    assert_eq!(hits[0].contextual_prefix.as_deref(), Some("prefix for 0"));
}

#[tokio::test]
async fn lancedb_dimension_mismatch_errors_loudly() {
    let tmp = TempDir::new().unwrap();
    let store = LanceDbVectorStore::open(tmp.path().join("kb.lance"), 4)
        .await
        .unwrap();
    let doc_id = DocumentId("rantai_lancedb_dim_mismatch".into());
    let chunks = vec![sample_chunk(0, "wrong dim")];
    // 5-dim embedding fed into a 4-dim collection.
    let bad = vec![vec![1.0, 0.0, 0.0, 0.0, 0.0]];

    let err = store
        .store_chunks(&doc_id, &chunks, &bad, "m")
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            datavault::KbError::DimensionMismatch {
                expected: 4,
                got: 5,
                ..
            }
        ),
        "expected DimensionMismatch, got: {err:?}"
    );

    // Query mismatch is also rejected pre-flight.
    let err2 = store
        .search_by_vector(&[1.0, 0.0, 0.0], 1, &SearchFilter::default())
        .await
        .unwrap_err();
    assert!(
        matches!(
            err2,
            datavault::KbError::DimensionMismatch {
                expected: 4,
                got: 3,
                ..
            }
        ),
        "expected DimensionMismatch on search, got: {err2:?}"
    );
}

#[tokio::test]
async fn lancedb_delete_chunks_by_document_removes_them() {
    let tmp = TempDir::new().unwrap();
    let store = LanceDbVectorStore::open(tmp.path().join("kb.lance"), 4)
        .await
        .unwrap();
    let doc_a = DocumentId("rantai_lancedb_del_a".into());
    let doc_b = DocumentId("rantai_lancedb_del_b".into());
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
async fn lancedb_chunk_count_matches_stored() {
    let tmp = TempDir::new().unwrap();
    let store = LanceDbVectorStore::open(tmp.path().join("kb.lance"), 4)
        .await
        .unwrap();
    let doc_id = DocumentId("rantai_lancedb_count".into());
    let n = 5;
    let chunks: Vec<Chunk> = (0..n)
        .map(|i| sample_chunk(i, &format!("chunk-{i}")))
        .collect();
    let embeds: Vec<Vec<f32>> = (0..n).map(|i| unit_vector(4, i % 4)).collect();
    store.store_chunks(&doc_id, &chunks, &embeds, "m").await.unwrap();
    assert_eq!(store.chunk_count(&doc_id).await.unwrap(), n);

    // chunk_counts batch view agrees with single-doc count.
    let counts = store
        .chunk_counts(&[doc_id.clone()])
        .await
        .unwrap();
    assert_eq!(counts.get(&doc_id).copied(), Some(n));
}

#[tokio::test]
async fn lancedb_update_chunk_embedding_changes_model_tag() {
    let tmp = TempDir::new().unwrap();
    let store = LanceDbVectorStore::open(tmp.path().join("kb.lance"), 4)
        .await
        .unwrap();
    let doc_id = DocumentId("rantai_lancedb_update".into());
    store
        .store_chunks(
            &doc_id,
            &[sample_chunk(0, "to be re-embedded")],
            &[unit_vector(4, 0)],
            "old-model",
        )
        .await
        .unwrap();

    // count_by_embedding_model before update reports the original tag.
    let pre = store.count_by_embedding_model().await.unwrap();
    let pre_old = pre
        .iter()
        .find(|(m, _)| m.as_deref() == Some("old-model"))
        .map(|(_, c)| *c)
        .unwrap_or(0);
    assert_eq!(pre_old, 1);

    // Update the one chunk with a new embedding + new model tag.
    let chunk_id = ChunkId(format!("{}_0", doc_id.0));
    store
        .update_chunk_embedding(&chunk_id, &unit_vector(4, 2), "new-model")
        .await
        .unwrap();

    // count_by_embedding_model after update reflects the swap.
    let post = store.count_by_embedding_model().await.unwrap();
    let post_new = post
        .iter()
        .find(|(m, _)| m.as_deref() == Some("new-model"))
        .map(|(_, c)| *c)
        .unwrap_or(0);
    let post_old = post
        .iter()
        .find(|(m, _)| m.as_deref() == Some("old-model"))
        .map(|(_, c)| *c)
        .unwrap_or(0);
    assert_eq!(post_new, 1, "post counts: {post:?}");
    assert_eq!(post_old, 0, "post counts: {post:?}");
}

#[tokio::test]
async fn lancedb_list_for_re_embed_paginates_and_filters() {
    let tmp = TempDir::new().unwrap();
    let store = LanceDbVectorStore::open(tmp.path().join("kb.lance"), 4)
        .await
        .unwrap();
    let doc_id = DocumentId("rantai_lancedb_reembed".into());
    let n = 4;
    let chunks: Vec<Chunk> = (0..n)
        .map(|i| sample_chunk(i, &format!("re-embed chunk {i}")))
        .collect();
    let embeds: Vec<Vec<f32>> = (0..n).map(|i| unit_vector(4, i % 4)).collect();
    store
        .store_chunks(&doc_id, &chunks, &embeds, "model-A")
        .await
        .unwrap();

    // skip_model = "model-A" should leave nothing to re-embed.
    let none = store
        .list_chunks_for_re_embed(10, None, Some("model-A"))
        .await
        .unwrap();
    assert!(
        none.is_empty(),
        "expected no rows when skip_model matches stored model, got {none:?}"
    );

    // skip_model = "model-B" should return every row (all are model-A,
    // so none are skipped). Pagination: batch_size=2 returns first
    // half; passing the last id back as after_id returns the second.
    let first = store
        .list_chunks_for_re_embed(2, None, Some("model-B"))
        .await
        .unwrap();
    assert_eq!(first.len(), 2, "first page: {first:?}");

    let cursor = first.last().unwrap().0 .0.clone();
    let second = store
        .list_chunks_for_re_embed(2, Some(&cursor), Some("model-B"))
        .await
        .unwrap();
    assert_eq!(second.len(), 2, "second page: {second:?}");

    // Pages must not overlap.
    let first_ids: Vec<String> = first.iter().map(|(id, _, _)| id.0.clone()).collect();
    for (id, _, _) in &second {
        assert!(
            !first_ids.contains(&id.0),
            "page overlap: id {} present in both pages",
            id.0
        );
    }

    // Every returned row is tagged with the original model.
    for (_, _, model) in first.iter().chain(second.iter()) {
        assert_eq!(model.as_deref(), Some("model-A"));
    }
}
