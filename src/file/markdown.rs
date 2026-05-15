//! Markdown file processor — port of `processMarkdown` in
//! `file-processor.ts:100-102`. There's no parsing or rewriting; the KB
//! chunker downstream consumes Markdown directly.

use std::path::Path;

use crate::KbResult;

/// Read a Markdown file as UTF-8 text. Errors bubble up as
/// [`crate::KbError::Io`].
pub async fn process_markdown(path: &Path) -> KbResult<String> {
    Ok(tokio::fs::read_to_string(path).await?)
}
