//! Runtime backend selection — Phase 4 of v0.2.
//!
//! Reads `DATAVAULT_*_BACKEND` env vars (parsed into [`crate::store`]
//! `*Backend` enums on [`crate::KbConfig`]) and assembles a [`DataLayer`]
//! from the chosen impls. Each non-default branch is gated by its
//! Cargo feature flag; selecting an absent backend at runtime surfaces
//! as a clear `KbError::Config` rather than a silent SQLite fallback.
//!
//! Path resolution: backends that need a local directory (Tantivy,
//! LanceDB, Cozo) default to a sibling of the SQLite DB path
//! (`<db_dir>/<backend>/`) when the operator hasn't set their dedicated
//! env var. Parents are created as needed so a fresh deployment "just
//! works" with only `DATAVAULT_DB_PATH` set.

use std::path::Path;
use std::sync::Arc;

use crate::store::{
    DataLayer, GraphBackend, GraphStore, LexicalBackend, LexicalStore, MetadataBackend,
    MetadataStore, VectorBackend, VectorStore,
};
use crate::{KbConfig, KbError, KbResult};

/// Build a [`DataLayer`] from the backend choices encoded in `cfg`.
///
/// Fast path: when all three mandatory backends are `Sqlite`, a single
/// `SqliteStore` is opened and cloned across the trait slots — avoiding
/// three concurrent SQLite connections at three different files.
///
/// Slow path: each trait slot is resolved independently. Backends gated
/// behind a feature flag the binary wasn't built with surface a config
/// error naming the missing feature.
pub async fn build_data_layer(cfg: &KbConfig, db_path: &Path) -> KbResult<DataLayer> {
    // Fast path — the default all-SQLite stack. This is the most common
    // configuration in practice (single-process deployments, tests, dev
    // boxes) so we short-circuit before doing per-trait dispatch.
    if cfg.metadata_backend == MetadataBackend::Sqlite
        && cfg.vector_backend == VectorBackend::Sqlite
        && cfg.lexical_backend == LexicalBackend::Sqlite
    {
        let store =
            Arc::new(crate::store::sqlite::SqliteStore::open(db_path, cfg.embedding_dim).await?);
        let mut layer = DataLayer::from_single(store);
        if let Some(graph) = build_graph(cfg, db_path).await? {
            layer = layer.with_graph(graph);
        }
        return Ok(layer);
    }

    let metadata = build_metadata(cfg, db_path).await?;
    let vector = build_vector(cfg, db_path).await?;
    let lexical = build_lexical(cfg, db_path).await?;
    let graph = build_graph(cfg, db_path).await?;

    Ok(DataLayer {
        metadata,
        vector,
        lexical,
        graph,
    })
}

async fn build_metadata(
    cfg: &KbConfig,
    db_path: &Path,
) -> KbResult<Arc<dyn MetadataStore>> {
    match cfg.metadata_backend {
        MetadataBackend::Sqlite => {
            let store =
                crate::store::sqlite::SqliteStore::open(db_path, cfg.embedding_dim).await?;
            Ok(Arc::new(store))
        }
        MetadataBackend::Postgres => {
            #[cfg(feature = "postgres-backend")]
            {
                let url = cfg.postgres_url.as_deref().ok_or_else(|| {
                    KbError::Config(
                        "DATAVAULT_POSTGRES_URL required when DATAVAULT_METADATA_BACKEND=postgres"
                            .into(),
                    )
                })?;
                let store = crate::store::postgres::PgMetadataStore::connect(url).await?;
                Ok(Arc::new(store))
            }
            #[cfg(not(feature = "postgres-backend"))]
            {
                let _ = db_path;
                Err(KbError::Config(
                    "DATAVAULT_METADATA_BACKEND=postgres selected but the \
                     `postgres-backend` Cargo feature is not enabled"
                        .into(),
                ))
            }
        }
    }
}

async fn build_vector(cfg: &KbConfig, db_path: &Path) -> KbResult<Arc<dyn VectorStore>> {
    match cfg.vector_backend {
        VectorBackend::Sqlite => {
            let store =
                crate::store::sqlite::SqliteStore::open(db_path, cfg.embedding_dim).await?;
            Ok(Arc::new(store))
        }
        VectorBackend::Zvec => {
            #[cfg(feature = "zvec-backend")]
            {
                let path = resolve_sibling(db_path, cfg.zvec_path.as_deref(), "zvec");
                ensure_parent(&path)?;
                let store = crate::store::zvec::ZvecVectorStore::open(&path, cfg.embedding_dim)
                    .await?;
                Ok(Arc::new(store))
            }
            #[cfg(not(feature = "zvec-backend"))]
            {
                let _ = db_path;
                Err(KbError::Config(
                    "DATAVAULT_VECTOR_BACKEND=zvec selected but the \
                     `zvec-backend` Cargo feature is not enabled"
                        .into(),
                ))
            }
        }
        VectorBackend::LanceDb => {
            #[cfg(feature = "lancedb-backend")]
            {
                let path = resolve_sibling(db_path, cfg.lancedb_path.as_deref(), "lancedb");
                ensure_parent(&path)?;
                let store =
                    crate::store::lancedb::LanceDbVectorStore::open(&path, cfg.embedding_dim)
                        .await?;
                Ok(Arc::new(store))
            }
            #[cfg(not(feature = "lancedb-backend"))]
            {
                let _ = db_path;
                Err(KbError::Config(
                    "DATAVAULT_VECTOR_BACKEND=lancedb selected but the \
                     `lancedb-backend` Cargo feature is not enabled"
                        .into(),
                ))
            }
        }
        VectorBackend::Qdrant => {
            #[cfg(feature = "qdrant-backend")]
            {
                let store = crate::store::qdrant::QdrantVectorStore::connect(
                    &cfg.qdrant_url,
                    &cfg.qdrant_collection,
                    cfg.embedding_dim,
                )
                .await?;
                Ok(Arc::new(store))
            }
            #[cfg(not(feature = "qdrant-backend"))]
            {
                let _ = db_path;
                Err(KbError::Config(
                    "DATAVAULT_VECTOR_BACKEND=qdrant selected but the \
                     `qdrant-backend` Cargo feature is not enabled"
                        .into(),
                ))
            }
        }
    }
}

async fn build_lexical(cfg: &KbConfig, db_path: &Path) -> KbResult<Arc<dyn LexicalStore>> {
    match cfg.lexical_backend {
        LexicalBackend::Sqlite => {
            let store =
                crate::store::sqlite::SqliteStore::open(db_path, cfg.embedding_dim).await?;
            Ok(Arc::new(store))
        }
        LexicalBackend::Tantivy => {
            #[cfg(feature = "tantivy-backend")]
            {
                let path = resolve_sibling(db_path, cfg.tantivy_path.as_deref(), "tantivy");
                ensure_dir(&path)?;
                let store = crate::store::tantivy::TantivyLexicalStore::open(&path).await?;
                Ok(Arc::new(store))
            }
            #[cfg(not(feature = "tantivy-backend"))]
            {
                let _ = db_path;
                Err(KbError::Config(
                    "DATAVAULT_LEXICAL_BACKEND=tantivy selected but the \
                     `tantivy-backend` Cargo feature is not enabled"
                        .into(),
                ))
            }
        }
        LexicalBackend::Quickwit => {
            #[cfg(feature = "quickwit-backend")]
            {
                let store = crate::store::quickwit::QuickwitLexicalStore::connect(
                    &cfg.quickwit_url,
                    &cfg.quickwit_index,
                )
                .await?;
                Ok(Arc::new(store))
            }
            #[cfg(not(feature = "quickwit-backend"))]
            {
                let _ = db_path;
                Err(KbError::Config(
                    "DATAVAULT_LEXICAL_BACKEND=quickwit selected but the \
                     `quickwit-backend` Cargo feature is not enabled"
                        .into(),
                ))
            }
        }
    }
}

async fn build_graph(
    cfg: &KbConfig,
    db_path: &Path,
) -> KbResult<Option<Arc<dyn GraphStore>>> {
    match cfg.graph_backend {
        GraphBackend::None => Ok(None),
        GraphBackend::Cozo => {
            #[cfg(feature = "cozo-backend")]
            {
                // v0.2 ships the `mem` engine only — see the dep notes in
                // Cargo.toml. `cozo_path`, when set, is reserved for the
                // forthcoming persistent variant; today we always use the
                // in-memory store and ignore the path.
                let _ = (db_path, &cfg.cozo_path);
                let store = crate::store::cozo::CozoGraphStore::open_in_mem()?;
                Ok(Some(Arc::new(store)))
            }
            #[cfg(not(feature = "cozo-backend"))]
            {
                let _ = db_path;
                Err(KbError::Config(
                    "DATAVAULT_GRAPH_BACKEND=cozo selected but the \
                     `cozo-backend` Cargo feature is not enabled"
                        .into(),
                ))
            }
        }
        GraphBackend::FalkorDb => {
            #[cfg(feature = "falkordb-backend")]
            {
                let store = crate::store::falkordb::FalkorGraphStore::connect(
                    &cfg.falkordb_url,
                    &cfg.falkordb_graph,
                )
                .await?;
                Ok(Some(Arc::new(store)))
            }
            #[cfg(not(feature = "falkordb-backend"))]
            {
                let _ = db_path;
                Err(KbError::Config(
                    "DATAVAULT_GRAPH_BACKEND=falkordb selected but the \
                     `falkordb-backend` Cargo feature is not enabled"
                        .into(),
                ))
            }
        }
    }
}

/// Resolve a backend-local path: explicit override wins, else
/// `<db_path.parent()>/<name>/`. Falls back to `./<name>` when
/// `db_path` has no parent (e.g. a bare `kb.db` in the CWD).
#[cfg(any(
    feature = "tantivy-backend",
    feature = "zvec-backend",
    feature = "lancedb-backend",
    feature = "cozo-backend"
))]
fn resolve_sibling(
    db_path: &Path,
    override_path: Option<&Path>,
    name: &str,
) -> std::path::PathBuf {
    if let Some(p) = override_path {
        return p.to_path_buf();
    }
    match db_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => std::path::PathBuf::from(format!("./{name}")),
    }
}

/// Ensure the parent directory of a file path exists. Used for backends
/// that take a *file* path (e.g. LanceDB dataset directory passed as a
/// path), where the parent must exist first.
#[cfg(any(feature = "lancedb-backend", feature = "zvec-backend"))]
fn ensure_parent(path: &Path) -> KbResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

/// Ensure a directory exists at `path`. Used for backends that take a
/// *directory* path directly (e.g. Tantivy's index directory).
#[cfg(feature = "tantivy-backend")]
fn ensure_dir(path: &Path) -> KbResult<()> {
    std::fs::create_dir_all(path)?;
    Ok(())
}
