//! `datavault` — agent-shellable CLI entrypoint.
//!
//! All output (success and error) goes to stdout. Exit codes:
//! - `0` — success.
//! - `1` — operational or internal failure.

use clap::Parser;

#[tokio::main(flavor = "multi_thread")]
async fn main() -> std::process::ExitCode {
    let args = datavault::cli::Args::parse();
    match datavault::cli::dispatch(args.command).await {
        Ok(code) => std::process::ExitCode::from(code as u8),
        Err(e) => {
            // TOON error block — matches the per-subcommand operational-error
            // format so downstream parsers see one shape.
            let row = serde_json::json!({
                "code": "internal",
                "message": format!("{e}"),
            });
            print!(
                "{}",
                datavault::api::format_toon("error", &[row], &["code", "message"]),
            );
            std::process::ExitCode::from(1)
        }
    }
}
