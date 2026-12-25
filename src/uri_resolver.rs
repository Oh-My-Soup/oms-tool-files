//! Pluggable internal URI dispatch (`help://`, `skill://`, `local://`, `spill://`, `mcp://`,
//! `proc://`, `rule://`, `memory://`) with fail-closed default when unregistered (`CS-34`).

use std::{collections::BTreeMap, fmt, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{ContentBlock, ToolInvocation};
use oms_sdk::{SdkError, ToolExecutionContext};
use serde::{Deserialize, Serialize};

/// Canonical OMS internal URI schemes supported by `read_file` dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InternalUriScheme {
    /// Built-in help documentation (`help://...`).
    Help,
    /// Installed skill documentation and assets (`skill://...`).
    Skill,
    /// Session-local scratch and plan files (`local://...`).
    Local,
    /// Spilled oversized tool outputs (`spill://...`).
    Spill,
    /// Model Context Protocol resources (`mcp://...`).
    Mcp,
    /// Managed background process logs and state (`proc://...`).
    Proc,
    /// Workspace or user rules (`rule://...`).
    Rule,
    /// Retrieval memory items (`memory://...`).
    Memory,
}

impl InternalUriScheme {
    /// All eight canonical internal URI schemes.
    pub const ALL: [Self; 8] = [
        Self::Help,
        Self::Skill,
        Self::Local,
        Self::Spill,
        Self::Mcp,
        Self::Proc,
        Self::Rule,
        Self::Memory,
    ];

    /// Parse a case-insensitive scheme identifier without `://`.
    pub fn parse(raw: &str) -> Option<Self> {
        if raw.eq_ignore_ascii_case("help") {
            Some(Self::Help)
        } else if raw.eq_ignore_ascii_case("skill") {
            Some(Self::Skill)
        } else if raw.eq_ignore_ascii_case("local") {
            Some(Self::Local)
        } else if raw.eq_ignore_ascii_case("spill") {
            Some(Self::Spill)
        } else if raw.eq_ignore_ascii_case("mcp") {
            Some(Self::Mcp)
        } else if raw.eq_ignore_ascii_case("proc") {
            Some(Self::Proc)
        } else if raw.eq_ignore_ascii_case("rule") {
            Some(Self::Rule)
        } else if raw.eq_ignore_ascii_case("memory") {
            Some(Self::Memory)
        } else {
            None
        }
    }

    /// Canonical lowercase scheme name without `://`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Help => "help",
            Self::Skill => "skill",
            Self::Local => "local",
            Self::Spill => "spill",
            Self::Mcp => "mcp",
            Self::Proc => "proc",
            Self::Rule => "rule",
            Self::Memory => "memory",
        }
    }
}

impl fmt::Display for InternalUriScheme {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Classification of a raw `path` string for URI dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UriClassification<'input> {
    /// Plain filesystem path (no `scheme://` prefix).
    FilesystemPath,
    /// Known OMS internal URI scheme (`help://`, `skill://`, ..., `memory://`).
    Internal {
        scheme: InternalUriScheme,
        /// Byte offset immediately after `scheme://`.
        body_offset: usize,
    },
    /// Unknown URI-shaped input (`foo://bar`) that must fail closed rather than open a file.
    UnsupportedScheme { scheme: &'input str },
}

/// Inspect `raw_path` for a `scheme://...` prefix without accepting Windows drive letters.
pub(crate) fn classify_uri_prefix(raw_path: &str) -> UriClassification<'_> {
    let Some((scheme, _)) = raw_path.split_once("://") else {
        return UriClassification::FilesystemPath;
    };
    if !is_valid_uri_scheme(scheme) {
        return UriClassification::FilesystemPath;
    }
    let body_offset = scheme.len().saturating_add(3);
    if let Some(known) = InternalUriScheme::parse(scheme) {
        UriClassification::Internal {
            scheme: known,
            body_offset,
        }
    } else {
        UriClassification::UnsupportedScheme { scheme }
    }
}

fn is_valid_uri_scheme(scheme: &str) -> bool {
    let mut bytes = scheme.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() || scheme.len() < 2 {
        return false;
    }
    bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'.' | b'-'))
}

/// Validated internal URI handed to an [`InternalUriResolver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedInternalUri {
    /// Canonical OMS internal URI scheme.
    pub scheme: InternalUriScheme,
    /// Scheme-specific target portion after `<scheme>://` (with read selectors stripped).
    pub target: String,
    /// Canonical normalized URI `<scheme>://<target>`.
    pub canonical_uri: String,
}

impl ParsedInternalUri {
    /// Build a [`ParsedInternalUri`] from a validated scheme and target body.
    pub fn new(scheme: InternalUriScheme, target: impl Into<String>) -> Result<Self, SdkError> {
        let target_str = target.into();
        if target_str.is_empty() {
            return Err(SdkError::InvalidArgument(format!(
                "internal URI `{}://` requires a non-empty target",
                scheme.as_str()
            )));
        }
        if target_str.bytes().any(|byte| byte == 0) {
            return Err(SdkError::InvalidArgument(
                "internal URI must not contain NUL bytes".into(),
            ));
        }
        let canonical_uri = format!("{}://{target_str}", scheme.as_str());
        Ok(Self {
            scheme,
            target: target_str,
            canonical_uri,
        })
    }
}

/// Resolved payload body returned by an [`InternalUriResolver`].
#[derive(Debug, Clone, PartialEq)]
pub enum ResolvedInternalContent {
    /// UTF-8 text payload (eligible for inline line selectors, conflict scanning, and hashline formatting).
    Text(String),
    /// Pre-structured multimodal content blocks returned directly by the resolver.
    Blocks(Vec<ContentBlock>),
}

/// Resource returned by [`InternalUriResolver::resolve`].
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedInternalResource {
    /// Display path shown in hashline headers and metadata (typically the canonical URI).
    pub display_path: String,
    /// Optional MIME media type (defaults to `"text/plain"` when `None`).
    pub media_type: Option<String>,
    /// Resolved body content.
    pub content: ResolvedInternalContent,
    /// Optional structured metadata object merged into `details_json`.
    pub metadata: serde_json::Value,
}

impl ResolvedInternalResource {
    /// Convenience constructor for a UTF-8 text internal resource.
    pub fn text(display_path: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            display_path: display_path.into(),
            media_type: Some("text/plain".to_owned()),
            content: ResolvedInternalContent::Text(text.into()),
            metadata: serde_json::Value::Null,
        }
    }

    /// Convenience constructor for pre-built [`ContentBlock`] output.
    pub fn blocks(
        display_path: impl Into<String>,
        media_type: impl Into<String>,
        blocks: Vec<ContentBlock>,
    ) -> Self {
        Self {
            display_path: display_path.into(),
            media_type: Some(media_type.into()),
            content: ResolvedInternalContent::Blocks(blocks),
            metadata: serde_json::Value::Null,
        }
    }
}

/// Pluggable async resolver for OMS internal URI schemes.
#[async_trait]
pub trait InternalUriResolver: Send + Sync {
    /// Resolve `uri` under the current invocation and host execution context.
    async fn resolve(
        &self,
        uri: &ParsedInternalUri,
        invocation: &ToolInvocation,
        ctx: &ToolExecutionContext,
    ) -> Result<ResolvedInternalResource, SdkError>;

    /// Schemes registered with this resolver (used to advertise only active schemes in tool
    /// descriptions). Defaults to empty.
    fn supported_schemes(&self) -> Vec<InternalUriScheme> {
        Vec::new()
    }
}

/// Per-scheme registry implementing [`InternalUriResolver`] with fail-closed default for
/// unregistered schemes (`CS-34`).
#[derive(Default, Clone)]
pub struct InternalUriRegistry {
    handlers: BTreeMap<InternalUriScheme, Arc<dyn InternalUriResolver>>,
}

impl fmt::Debug for InternalUriRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let schemes: Vec<&str> = self.handlers.keys().map(|scheme| scheme.as_str()).collect();
        formatter
            .debug_struct("InternalUriRegistry")
            .field("registered_schemes", &schemes)
            .finish()
    }
}

impl InternalUriRegistry {
    /// Create an empty registry where every internal URI scheme fails closed until registered.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a handler for a specific [`InternalUriScheme`].
    pub fn register(
        mut self,
        scheme: InternalUriScheme,
        handler: Arc<dyn InternalUriResolver>,
    ) -> Self {
        self.handlers.insert(scheme, handler);
        self
    }

    /// Returns `true` when `scheme` has a registered resolver.
    pub fn is_registered(&self, scheme: InternalUriScheme) -> bool {
        self.handlers.contains_key(&scheme)
    }
}

#[async_trait]
impl InternalUriResolver for InternalUriRegistry {
    async fn resolve(
        &self,
        uri: &ParsedInternalUri,
        invocation: &ToolInvocation,
        ctx: &ToolExecutionContext,
    ) -> Result<ResolvedInternalResource, SdkError> {
        let Some(handler) = self.handlers.get(&uri.scheme) else {
            return Err(SdkError::CapabilityDenied(format!(
                "internal URI scheme `{}://` is not registered",
                uri.scheme.as_str()
            )));
        };
        handler.resolve(uri, invocation, ctx).await
    }

    fn supported_schemes(&self) -> Vec<InternalUriScheme> {
        self.handlers.keys().copied().collect()
    }
}
