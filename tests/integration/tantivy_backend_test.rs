//! Integration tests for the Tantivy-backed `LexicalStore` impl.
//!
//! Every test uses a fresh `TempDir` for on-disk variants and the
//! `open_in_ram` shortcut for the memory-only case. We deliberately
//! avoid mixing the on-disk store with the SqliteStore tests' DB path —
//! Tantivy expects a directory, SqliteStore a file.

use tempfile::TempDir;

use datavault::store::tantivy::TantivyLexicalStore;
use datavault::store::LexicalStore;
use datavault::{ChunkId, DocumentId};

/// End-to-end happy path: index two docs, search for a term that hits
/// one of them, verify the returned hit carries the expected ids /
/// content / positive score.
#[tokio::test]
async fn tantivy_index_and_bm25_search_returns_hits() {
    let tmp = TempDir::new().unwrap();
    let store = TantivyLexicalStore::open(tmp.path()).await.unwrap();

    let doc_id = DocumentId("rantai_doc_fox".into());
    store
        .index_chunk(
            &ChunkId("rantai_doc_fox_0".into()),
            &doc_id,
            "the quick brown fox jumps",
        )
        .await
        .unwrap();
    store
        .index_chunk(
            &ChunkId("rantai_doc_fox_1".into()),
            &doc_id,
            "lazy dog sleeps quietly",
        )
        .await
        .unwrap();
    store.commit().await.unwrap();

    let hits = store.bm25_search("fox", 10).await.unwrap();
    assert_eq!(hits.len(), 1, "exactly one chunk contains 'fox'");
    assert_eq!(hits[0].id.0, "rantai_doc_fox_0");
    assert_eq!(hits[0].document_id.0, doc_id.0);
    assert!(hits[0].content.contains("fox"));
    assert!(
        hits[0].score > 0.0,
        "tantivy returns positive BM25 scores for matching docs (got {})",
        hits[0].score
    );
}

/// Score is positive AND a more specific multi-term match outranks a
/// single-term one. This pins down the "tantivy scores like Lucene" part
/// of the contract — relative ordering matters more than absolute value.
#[tokio::test]
async fn tantivy_score_is_positive_and_relative() {
    let store = TantivyLexicalStore::open_in_ram().unwrap();
    let doc_id = DocumentId("rantai_doc_score".into());

    store
        .index_chunk(
            &ChunkId("rantai_doc_score_0".into()),
            &doc_id,
            "alpha beta gamma",
        )
        .await
        .unwrap();
    store
        .index_chunk(
            &ChunkId("rantai_doc_score_1".into()),
            &doc_id,
            "alpha delta epsilon",
        )
        .await
        .unwrap();
    store.commit().await.unwrap();

    // Multi-term query — "alpha beta" should rank the chunk that contains
    // both terms above the one that only contains "alpha".
    let hits = store.bm25_search("alpha beta", 10).await.unwrap();
    assert!(!hits.is_empty(), "at least one hit for 'alpha beta'");
    let beta_hit = hits
        .iter()
        .find(|h| h.id.0 == "rantai_doc_score_0")
        .expect("chunk with both terms must be returned");
    assert!(beta_hit.score > 0.0);
    if let Some(epsilon_hit) = hits.iter().find(|h| h.id.0 == "rantai_doc_score_1") {
        assert!(
            beta_hit.score >= epsilon_hit.score,
            "chunk matching both terms must rank >= chunk matching one (got {} vs {})",
            beta_hit.score,
            epsilon_hit.score
        );
    }
}

/// `unindex_chunk` removes the row. Re-search after commit returns
/// nothing for the previously-indexed term.
#[tokio::test]
async fn tantivy_unindex_removes_chunk() {
    let store = TantivyLexicalStore::open_in_ram().unwrap();
    let doc_id = DocumentId("rantai_doc_unidx".into());
    let chunk_id = ChunkId("rantai_doc_unidx_0".into());

    store
        .index_chunk(&chunk_id, &doc_id, "uniquetokenxyzzy")
        .await
        .unwrap();
    store.commit().await.unwrap();
    let pre = store.bm25_search("uniquetokenxyzzy", 10).await.unwrap();
    assert_eq!(pre.len(), 1, "indexed chunk visible before unindex");

    store.unindex_chunk(&chunk_id).await.unwrap();
    store.commit().await.unwrap();
    let post = store.bm25_search("uniquetokenxyzzy", 10).await.unwrap();
    assert!(
        post.is_empty(),
        "chunk must be invisible after unindex + commit"
    );
}

/// In-RAM variant runs the same write→search cycle without touching
/// disk. Pinned separately so a regression in the RamDirectory path is
/// caught even when the on-disk tests pass.
#[tokio::test]
async fn tantivy_in_ram_index_works() {
    let store = TantivyLexicalStore::open_in_ram().unwrap();
    let doc_id = DocumentId("rantai_doc_ram".into());

    store
        .index_chunk(
            &ChunkId("rantai_doc_ram_0".into()),
            &doc_id,
            "in-memory tantivy is searchable",
        )
        .await
        .unwrap();
    store.commit().await.unwrap();

    let hits = store.bm25_search("memory", 5).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].document_id.0, "rantai_doc_ram");
}

/// Edge case: empty query string returns an empty result vector without
/// hitting the parser. Mirrors the SQLite impl's contract.
#[tokio::test]
async fn tantivy_empty_query_returns_empty() {
    let store = TantivyLexicalStore::open_in_ram().unwrap();
    let hits = store.bm25_search("   ", 5).await.unwrap();
    assert!(hits.is_empty());
}
