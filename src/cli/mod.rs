//! `datavault` CLI surface.
//!
//! Sub-modules:
//! - [`commands`] — the `Args`/`Command` clap types and per-subcommand
//!   handlers.
//! - [`dispatch`] — top-level dispatch (re-exported here as
//!   [`crate::cli::dispatch`]) plus the `resolve_db_path` helper.
//!
//! See [`commands::dispatch`] for the entry point used by the binaries.

pub mod commands;

pub use commands::{dispatch, resolve_db_path, Args, Command};
