//! `datavault-server` — HTTP server exposing `/api/v1/kb/*` routes.
//!
//! Pairs with the `datavault` CLI: same on-disk database, same env-driven
//! config. The server is intentionally minimal — bearer-token auth via a
//! comma-separated allow-list. For richer policy (per-route ACLs, OIDC,
//! mTLS), front it with a reverse proxy.

use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "datavault-server",
    about = "Knowledge Base HTTP server — JSON API for ingest, search, maintain",
    version
)]
struct ServerArgs {
    /// Bind address (host:port). Use `0.0.0.0:8080` to listen on every
    /// interface; defaults to loopback for safety.
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: String,

    /// Require bearer-token auth on every route.
    #[arg(long)]
    require_auth: bool,

    /// Comma-separated list of valid bearer tokens. Read from
    /// `DATAVAULT_AUTH_TOKENS` if the flag is omitted. Tokens are matched
    /// verbatim against the `Authorization: Bearer <token>` header.
    #[arg(long, env = "DATAVAULT_AUTH_TOKENS")]
    tokens: Option<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = ServerArgs::parse();

    // Phase 4 (v0.2): pre-flight the backend selection at boot so a
    // misconfigured deployment (missing DATAVAULT_POSTGRES_URL, a
    // backend whose Cargo feature isn't compiled in, etc.) fails fast
    // with a clear log line — instead of returning 503 on every
    // request the first time the lazy `ensure_kb_ctx` tries to build.
    // We discard the layer; the router's cache will reopen on first
    // request, but boot has already validated the env.
    let cfg = datavault::KbConfig::from_env().map_err(|e| {
        eprintln!("datavault-server: invalid config: {e}");
        e
    })?;
    let db_path = datavault::cli::resolve_db_path();
    if let Err(e) = datavault::build_data_layer(&cfg, &db_path).await {
        // Do not log connection strings verbatim — `cfg` carries the
        // raw URLs (postgres / qdrant / quickwit / falkordb) which may
        // contain credentials. Print only the backend choices + error.
        eprintln!(
            "datavault-server: backend init failed (metadata={:?} vector={:?} lexical={:?} graph={:?}): {e}",
            cfg.metadata_backend,
            cfg.vector_backend,
            cfg.lexical_backend,
            cfg.graph_backend
        );
        return Err(e.into());
    }

    let valid_tokens: Vec<String> = args
        .tokens
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(String::from)
        .collect();
    let auth = datavault::api::AuthConfig {
        require_bearer: args.require_auth,
        valid_tokens,
    };
    let state = datavault::api::AppState::new(auth);
    let app = datavault::api::router(state);
    let listener = tokio::net::TcpListener::bind(&args.bind).await?;
    println!(
        "datavault-server listening on http://{} (backends: metadata={:?} vector={:?} lexical={:?} graph={:?})",
        args.bind,
        cfg.metadata_backend,
        cfg.vector_backend,
        cfg.lexical_backend,
        cfg.graph_backend
    );
    axum::serve(listener, app).await?;
    Ok(())
}
