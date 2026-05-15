//! HTTP API surface for the Knowledge Base.
//!
//! Sub-modules:
//! - [`router`] — the axum router and request handlers.
//! - [`state`] — `AppState` and bearer-token auth config.
//! - [`toon`] — Token-Optimized Object Notation formatter (shared with the
//!   CLI; useful here for stable JSON error rendering during tests).

pub mod router;
pub mod state;
pub mod toon;

pub use router::router;
pub use state::{AppState, AuthConfig};
pub use toon::{format_toon, serialize_value};
