//! `oms-tool-files` — Confined brokered read-only workspace filesystem tools (`read_file`,
//! `list_dir`, `grep`, `glob`) for OMS v2 (RFC-0001 v5).
//!
//! # Security Architecture
//! - `#![forbid(unsafe_code)]`
//! - Never opens workspace files via ambient `std::fs`: all filesystem access goes strictly
//!   through [`oms_sdk::HostCapProxy`] broker callbacks (`fs_read`, `fs_list`, `fs_stat`,
//!   `fs_glob`, `fs_grep`).
//! - Lexically validates every relative path via [`oms_contracts::RelativeResourcePath::parse`],
//!   checks `granted_capabilities` fail-closed (`CS-34`), and forwards fencing epochs
//!   (`lease_epoch`, `policy_epoch`, `capability_epoch`) from the invocation's
//!   [`oms_contracts::AuthorizationBinding`] to the host capability broker.
//! - Designed to run under `oms-confinement` with zero direct filesystem visibility
//!   (`read_only_paths = []`, `allow_network = false`, `allow_subprocess = false`).

#![forbid(unsafe_code)]

mod glob;
mod glob_filter;
mod grep;
mod grep_scan;
mod hashline;
mod image_read;
mod list_dir;
mod notebook;
mod read_file;
mod read_selector;
mod read_uri;
#[cfg(test)]
mod tests;
mod uri_resolver;

use std::sync::Arc;

pub use glob::{DEFAULT_GLOB_MAX_RESULTS, GlobFileType, GlobTool, MAX_GLOB_RESULTS_CAP};
pub use glob_filter::{GlobFilterSet, MAX_GLOB_PATTERN_BYTES, MAX_GLOB_PATTERNS_COUNT};
pub use grep::{
    DEFAULT_GREP_LIMIT, DEFAULT_MULTI_FILE_MATCH_CAP, DEFAULT_SINGLE_FILE_MATCH_CAP,
    GrepProvenanceRecord, GrepProvenanceRecorder, GrepTool, MAX_GREP_CONTEXT_LINES,
    MAX_GREP_FILE_BYTES, MAX_GREP_LIMIT_CAP, MAX_GREP_LINE_BYTES, MAX_GREP_OUTPUT_BYTES,
    MAX_GREP_TOTAL_FILE_TEXT_BYTES, MAX_PER_FILE_MATCH_CAP,
};
pub use hashline::{
    StripHashlineResult, compute_hashline_tag, compute_line_hash_tag, find_read_truncation_marker,
    format_hashline_line, is_read_truncation_notice, strip_hashline_prefixes,
};
pub use image_read::{
    DEFAULT_MAX_IMAGE_READ_BYTES, ImageBlobRecorder, ImageDimensions, sniff_image_dimensions,
    sniff_raster_image_mime,
};
pub use list_dir::{DEFAULT_MAX_LIST_ENTRIES, ListDirTool, MAX_LIST_ENTRIES_CAP};
pub use notebook::{
    NotebookCellType, NotebookError, NotebookProjection, is_notebook_path, notebook_to_cell_view,
};
use oms_contracts::{
    CapabilityEpoch, ConflictFootprint, ContractSlot, LeaseEpoch, PolicyEpoch, ResourceHandleId,
    ToolInvocation, TrustClass,
};
use oms_sdk::{RpcToolServer, SdkError, default_handshake_info};
use oms_wire::{WireLimits, proto::HandshakeInfo};
pub use read_file::{
    DEFAULT_MAX_READ_BYTES, MAX_HASHLINE_FILE_BYTES, MAX_READ_BYTES_CAP, ObservableReadFileTool,
    ReadFileObserver, ReadFileTool,
};
pub use read_selector::{
    ConflictBlock, LineRange, ParsedReadSelector, ResolvedReadSelector, parse_line_ranges,
    parse_selector, scan_conflict_blocks, split_path_and_selector,
};
pub use uri_resolver::{
    InternalUriRegistry, InternalUriResolver, InternalUriScheme, ParsedInternalUri,
    ResolvedInternalContent, ResolvedInternalResource,
};

/// Canonical OMS module identifier advertised in `oms-module.toml` and RPC `Hello`.
pub const MODULE_ID: &str = "oms/tool-files";

/// Canonical OMS publisher identifier advertised in `oms-module.toml`.
pub const PUBLISHER_ID: &str = "oms-dev";

/// Semantic package version of `oms-tool-files`.
pub const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default placeholder root handle advertised in static tool descriptors and manifest.
pub const DEFAULT_ROOT_HANDLE: &str = "workspace-root";

/// Default root handle applied when tool callers omit `root_handle` at invocation time.
pub const IMPLICIT_WORKSPACE_ROOT_HANDLE: &str = "workspace";

/// Embedded `oms-module.toml` manifest for this tool module.
pub fn module_manifest_toml() -> &'static str {
    include_str!("../oms-module.toml")
}

/// Build the RPC [`HandshakeInfo`] advertised by `oms-tool-files`.
pub fn handshake_info(limits: &WireLimits) -> HandshakeInfo {
    default_handshake_info(
        MODULE_ID,
        MODULE_VERSION,
        TrustClass::ConfinedNative,
        &[ContractSlot::Tool],
        limits,
    )
}

/// Build a ready-to-serve [`RpcToolServer`] hosting the confined read-only RPC tools
/// (`read_file` and `list_dir`).
pub fn build_rpc_server() -> RpcToolServer {
    let limits = WireLimits::default();
    RpcToolServer::new(handshake_info(&limits))
        .with_limits(limits)
        .with_tool(Arc::new(ReadFileTool))
        .with_tool(Arc::new(ListDirTool))
}

/// Resolve an optional caller-supplied `root_handle`, defaulting to
/// [`IMPLICIT_WORKSPACE_ROOT_HANDLE`] (`"workspace"`) when omitted.
pub(crate) fn resolve_root_handle(raw: Option<String>) -> Result<ResourceHandleId, SdkError> {
    let handle = raw.unwrap_or_else(|| IMPLICIT_WORKSPACE_ROOT_HANDLE.to_owned());
    Ok(ResourceHandleId::new(handle)?)
}

/// Read tools read the workspace, so a later mutating call in the batch waits for them.
#[expect(
    clippy::expect_used,
    reason = "DEFAULT_ROOT_HANDLE is a constant valid handle id"
)]
fn workspace_read() -> ConflictFootprint {
    ConflictFootprint {
        read_resources: vec![
            ResourceHandleId::new(DEFAULT_ROOT_HANDLE).expect("static root handle must be valid"),
        ],
        ..ConflictFootprint::default()
    }
}

fn extract_fencing_epochs(
    invocation: &ToolInvocation,
) -> (LeaseEpoch, PolicyEpoch, CapabilityEpoch) {
    match &invocation.binding {
        Some(binding) => (
            binding.lease_epoch,
            binding.policy_epoch,
            binding.capability_epoch,
        ),
        None => (
            LeaseEpoch::initial(),
            PolicyEpoch::initial(),
            CapabilityEpoch::initial(),
        ),
    }
}
