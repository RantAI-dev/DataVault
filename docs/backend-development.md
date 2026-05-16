# Backend development

## Known build issues

### Zvec backend (`zvec-backend`)

The upstream `zvec-sys` v0.3.1 crate vendors RocksDB 8.1.1, which fails to compile on
modern Linux toolchains (current Arch with cmake 4.x + glibc 2.40+ + kernel headers
6.x). Two workarounds known to make the build succeed:

1. **Install cmake 3.x** alongside cmake 4.x and prepend its bin dir to `PATH` before
   `cargo build --features zvec-backend`.
2. **Use the upstream-blessed toolchain** (Ubuntu 22.04 + gcc 11 + cmake 3.22). Zvec
   builds clean on this baseline per Alibaba's CI.

A patched `zvec-sys` that upgrades to RocksDB 9.x (which compiles on modern toolchains)
is pending upstream. Once available, this section can be removed.

Until then, the `zvec-backend` integration tests in `tests/integration/zvec_backend_test.rs`
are gated `#[ignore]` and will only run on environments where `cargo build --features
zvec-backend` succeeds (run via `cargo test --features zvec-backend -- --ignored`).

## Overview

DataVault v0.2 ships multiple storage backends per trait:

| Trait           | Default (embedded)              | Phase 2 alternatives          | Phase 3 server-mode       |
|-----------------|---------------------------------|-------------------------------|---------------------------|
| `MetadataStore` | `sqlite::SqliteStore`           | —                             | `postgres::PgMetadataStore` |
| `VectorStore`   | `sqlite::SqliteStore` (vec0)    | `zvec`                        | `qdrant::QdrantVectorStore` |
| `LexicalStore`  | `sqlite::SqliteStore` (FTS5)    | `tantivy`                     | `quickwit::QuickwitLexicalStore` |
| `GraphStore`    | — (none)                        | `cozo` (in-memory)            | `falkordb::FalkorGraphStore` |

Each Phase 3 backend lives behind a Cargo feature flag and is **off by default**:

- `postgres-backend` — pulls `sqlx-core` + `sqlx-postgres` 0.8.6.
- `qdrant-backend` — pulls `qdrant-client` 1.18 (gRPC via tonic).
- `quickwit-backend` — no new dep; talks REST via the existing `reqwest`.
- `falkordb-backend` — pulls `falkordb` 0.2 (Redis-protocol Cypher client).

## Running the server-backend tests

The integration tests for these backends are `#[ignore]`-gated so the
default `cargo test` flow does not require any service to be running.
To exercise them, bring up the dev stack and pass `--ignored`:

```bash
# Bring up all four services (postgres, qdrant, quickwit, falkordb).
docker compose -f docker-compose.dev.yml up -d

# Wait a couple of seconds for postgres/quickwit to finish bootstrapping.
# (`docker compose ps` shows healthcheck status.)

# Run the ignored tests for every Phase 3 backend.
cargo test \
    --features 'postgres-backend qdrant-backend quickwit-backend falkordb-backend' \
    -- --ignored

# Tear down + drop volumes.
docker compose -f docker-compose.dev.yml down -v
```

Run a single backend in isolation by enabling only its feature:

```bash
docker compose -f docker-compose.dev.yml up -d postgres
cargo test --features postgres-backend -- --ignored postgres_
```

## Environment overrides

The tests read connect endpoints from environment variables, falling
back to the `docker-compose.dev.yml` defaults:

| Variable                          | Default                                                          | Used by              |
|-----------------------------------|------------------------------------------------------------------|----------------------|
| `DATAVAULT_TEST_PG_URL`           | `postgres://datavault:datavault@localhost:5432/datavault_test`   | `postgres_backend_test.rs` |
| `DATAVAULT_TEST_QDRANT_URL`       | `http://localhost:6334`                                          | `qdrant_backend_test.rs`   |
| `DATAVAULT_TEST_QUICKWIT_URL`     | `http://localhost:7280`                                          | `quickwit_backend_test.rs` |
| `DATAVAULT_TEST_FALKORDB_URL`     | `redis://localhost:6379`                                         | `falkordb_backend_test.rs` |

Set any of these to point at a different host (e.g. a shared dev DB or
a cloud-managed Qdrant) before invoking `cargo test`.

## Adding a new backend

Each backend implements **one** of the four traits in `src/store/mod.rs`
(`MetadataStore`, `VectorStore`, `LexicalStore`, `GraphStore`). The
conventions across the existing backends:

1. **Module layout**: `src/store/<name>/{mod,store}.rs`. Optional
   `schema.rs` for SQL migrations.
2. **Feature flag**: `<name>-backend` in `Cargo.toml`, gating the
   module from `src/store/mod.rs` with `#[cfg(feature = "...")]`.
3. **Constructor**: `connect(url, ...) -> KbResult<Self>` for server
   backends, `open(path)` / `open_in_ram()` for embedded ones.
   `connect` should run any schema migration so a misconfigured server
   surfaces at boot, not on first write.
4. **Error mapping**: wrap the upstream error type into
   `KbError::Other(format!("<backend>: {e}"))`. Don't leak connect
   URLs (they may contain passwords).
5. **Async**: every trait impl uses `#[async_trait]`. For sync
   upstream libraries (e.g. rusqlite, cozo) wrap calls in
   `tokio::task::spawn_blocking`.
6. **Tests**: `tests/integration/<name>_backend_test.rs`, included
   from `tests/integration.rs` behind the same feature gate. Tests
   that need an external service should be `#[ignore]`-gated with a
   message pointing at the env var that configures the endpoint.

## Phase 3 design notes

### PostgreSQL (sqlx)

We deliberately depend on `sqlx-core` + `sqlx-postgres` directly
instead of the `sqlx` umbrella. The umbrella declares `sqlx-sqlite` as
an optional dep, and cargo's resolver still evaluates a version even
when the `sqlite` feature is off — which pulls `libsqlite3-sys ^0.30.1`
and collides with `rusqlite`'s `libsqlite3-sys ^0.35.0` over the shared
`links = "sqlite3"`. Splitting the dep avoids `sqlx-sqlite` entirely
and is functionally identical for the methods `MetadataStore` needs.

### Qdrant (qdrant-client)

Qdrant's `PointId` only accepts UUID or `u64`. Our `ChunkId` is an
opaque string, so we derive a deterministic UUID v5 from it (fixed
namespace) — same input always maps to the same point id, so
`update_chunk_embedding` and `store_chunks` round-trip without an
external id table.

### Quickwit (REST)

Quickwit has no first-party Rust client. Integration is via the v1
REST API (`POST /api/v1/{index}/{ingest,search,delete-tasks}`). The
crate already depends on `reqwest`, so the feature flag is just a
module gate. `commit()` calls `?commit=force` on the ingest endpoint
so tests can observe writes synchronously instead of waiting for the
auto-commit window.

### FalkorDB (Redis protocol)

FalkorDB is a Redis Module — Cypher queries are issued via
`GRAPH.QUERY` over the Redis wire format. The `falkordb` crate wraps
the `redis` crate; we use its async variant. Because
`falkordb::QueryBuilder::with_params` inlines parameter values
verbatim without escaping, we build the Cypher query manually with
an `escape_cypher_str` helper to neutralize quotes / backslashes in
caller-supplied entity names.

## Configuring backends

Phase 4 of v0.2 wires every backend impl through a single factory
(`datavault::build_data_layer`) driven by `DATAVAULT_*_BACKEND` env
vars. Both the `datavault` CLI and the `datavault-server` HTTP
service read these at startup; misconfiguration (selecting a backend
whose feature isn't compiled in, or a server backend with no
connection string) fails fast with a clear `KbError::Config`,
**never** a silent SQLite fallback.

### Full env-var table

| Variable                          | Default                       | Required when                                            |
|-----------------------------------|-------------------------------|----------------------------------------------------------|
| `DATAVAULT_METADATA_BACKEND`      | `sqlite`                      | always — accepts `sqlite` \| `postgres`                  |
| `DATAVAULT_VECTOR_BACKEND`        | `sqlite`                      | always — accepts `sqlite` \| `zvec`¹ \| `qdrant`         |
| `DATAVAULT_LEXICAL_BACKEND`       | `sqlite`                      | always — accepts `sqlite` \| `tantivy` \| `quickwit`     |
| `DATAVAULT_GRAPH_BACKEND`         | `none`                        | always — accepts `none` \| `cozo` \| `falkordb`          |
| `DATAVAULT_POSTGRES_URL`          | —                             | `metadata=postgres`                                      |
| `DATAVAULT_QDRANT_URL`            | `http://localhost:6334`       | `vector=qdrant`                                          |
| `DATAVAULT_QDRANT_COLLECTION`     | `datavault_chunks`            | `vector=qdrant`                                          |
| `DATAVAULT_QUICKWIT_URL`          | `http://localhost:7280`       | `lexical=quickwit`                                       |
| `DATAVAULT_QUICKWIT_INDEX`        | `datavault_lexical`           | `lexical=quickwit`                                       |
| `DATAVAULT_FALKORDB_URL`          | `redis://localhost:6379`      | `graph=falkordb`                                         |
| `DATAVAULT_FALKORDB_GRAPH`        | `datavault_graph`             | `graph=falkordb`                                         |
| `DATAVAULT_TANTIVY_PATH`          | `<db_dir>/tantivy/`           | `lexical=tantivy` (optional override)                    |
| `DATAVAULT_ZVEC_PATH`             | `<db_dir>/zvec/`              | `vector=zvec` (optional override)                        |
| `DATAVAULT_COZO_PATH`             | in-memory                     | reserved for the future persistent Cozo variant          |
| `DATAVAULT_DB_PATH`               | platform data dir / `./kb.db` | always (Sqlite DB file + sibling-path anchor)            |

¹ `zvec` is the fastest embedded vector backend; see "Known build issues" before enabling.

Path-style env vars default to siblings of `DATAVAULT_DB_PATH` (e.g.
when `DATAVAULT_DB_PATH=/data/datavault/kb.db`, Tantivy lives at
`/data/datavault/tantivy/`). Operators only need to set the path
overrides when they want the indexes on a different volume.

### Example deployments

#### 1) Default embedded SQLite stack (no env needed)

```bash
# A bare invocation uses SQLite for metadata/vector/lexical, no graph.
# The factory short-circuits into the single-store fast path.
datavault list
```

This is what existing v0.1 deployments get for free — no migration.

#### 2) Postgres + Qdrant + Tantivy hybrid

Operators who already run Postgres + Qdrant + want faster local BM25:

```bash
export DATAVAULT_METADATA_BACKEND=postgres
export DATAVAULT_VECTOR_BACKEND=qdrant
export DATAVAULT_LEXICAL_BACKEND=tantivy

export DATAVAULT_POSTGRES_URL='postgres://datavault:secret@db.internal:5432/kb'
export DATAVAULT_QDRANT_URL='http://qdrant.internal:6334'
export DATAVAULT_QDRANT_COLLECTION=prod_chunks

# DATAVAULT_TANTIVY_PATH defaults to <DATAVAULT_DB_PATH parent>/tantivy/
export DATAVAULT_DB_PATH=/var/lib/datavault/kb.db

# Build needs the matching features compiled in.
cargo run --release \
    --features 'postgres-backend qdrant-backend tantivy-backend' \
    --bin datavault-server -- --bind 0.0.0.0:8080
```

#### 3) Fully embedded: Cozo for graph, Zvec for vectors

A laptop-friendly setup with no external services and a knowledge graph:

```bash
export DATAVAULT_VECTOR_BACKEND=zvec
export DATAVAULT_GRAPH_BACKEND=cozo
# Metadata + lexical stay on SQLite (the default).

cargo run \
    --features 'zvec-backend cozo-backend' \
    --bin datavault -- list
```

Zvec writes to `<db_dir>/zvec/`, Cozo runs in-memory (v0.2 ships
only the `mem` engine; persistent Cozo is deferred to a later phase).
See "Known build issues" below before enabling `zvec-backend`.

#### 4) Fully server: Postgres + Qdrant + Quickwit + FalkorDB

Production-style, every trait talks to its own service:

```bash
export DATAVAULT_METADATA_BACKEND=postgres
export DATAVAULT_VECTOR_BACKEND=qdrant
export DATAVAULT_LEXICAL_BACKEND=quickwit
export DATAVAULT_GRAPH_BACKEND=falkordb

export DATAVAULT_POSTGRES_URL='postgres://datavault@db:5432/kb'
export DATAVAULT_QDRANT_URL='http://qdrant:6334'
export DATAVAULT_QUICKWIT_URL='http://quickwit:7280'
export DATAVAULT_FALKORDB_URL='redis://falkordb:6379'

cargo run --release \
    --features 'postgres-backend qdrant-backend quickwit-backend falkordb-backend' \
    --bin datavault-server -- --bind 0.0.0.0:8080
```

The server logs the resolved tuple on the boot listen line, e.g.

```
datavault-server listening on http://0.0.0.0:8080 (backends: metadata=Postgres vector=Qdrant lexical=Quickwit graph=FalkorDb)
```

Connection strings are deliberately **not** logged — they may carry
credentials.

### Failure modes

- **Backend selected but feature not compiled in** → `KbError::Config`
  naming both the env var and the missing Cargo feature, e.g.
  `"DATAVAULT_VECTOR_BACKEND=qdrant selected but the qdrant-backend
  Cargo feature is not enabled"`.
- **Postgres metadata without `DATAVAULT_POSTGRES_URL`** → `KbError::Config`
  naming the missing URL var. No SQLite fallback.
- **Unknown enum value** (e.g. `DATAVAULT_VECTOR_BACKEND=qdarnt`) →
  `KbConfig::from_env()` rejects it at parse time, before the factory
  is reached. Catches typos before they hit production.
