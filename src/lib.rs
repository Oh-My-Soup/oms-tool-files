//! `oms-tool-files` — Confined read-only RPC filesystem tool (`read_file`, `list_dir`)
//! for OMS v2 (RFC-0001 v5, Phase 1C, Scenarios 7 & 9).
//!
//! # Security Architecture
//! - `#![forbid(unsafe_code)]`
//! - Never opens workspace files directly: all filesystem access goes strictly through
//!   [`oms_sdk::HostCapProxy`] mid-invocation `HostCall` callbacks (`fs_read` / `fs_list`).
//! - Lexically validates every relative path via [`oms_contracts::RelativeResourcePath::parse`]
//!   and forwards fencing epochs (`lease_epoch`, `policy_epoch`, `capability_epoch`) from
//!   the invocation's [`oms_contracts::AuthorizationBinding`] to the host capability broker.
//! - Designed to run under `oms-confinement` with zero direct filesystem visibility
//!   (`read_only_paths = []`, `allow_network = false`, `allow_subprocess = false`).

#![forbid(unsafe_code)]

mod hashline;
mod list_dir;
mod read_file;
#[cfg(test)]
mod tests;

use std::sync::Arc;

pub use hashline::compute_hashline_tag;
pub use list_dir::{DEFAULT_MAX_LIST_ENTRIES, ListDirTool, MAX_LIST_ENTRIES_CAP};
use oms_contracts::{
    CapabilityEpoch, ConflictFootprint, ContractSlot, LeaseEpoch, PolicyEpoch, ResourceHandleId,
    ToolInvocation, TrustClass,
};
use oms_sdk::{RpcToolServer, default_handshake_info};
use oms_wire::{WireLimits, proto::HandshakeInfo};
pub use read_file::{
    DEFAULT_MAX_READ_BYTES, MAX_HASHLINE_FILE_BYTES, MAX_READ_BYTES_CAP, ObservableReadFileTool,
    ReadFileObserver, ReadFileTool,
};

/// Canonical OMS module identifier advertised in `oms-module.toml` and RPC `Hello`.
pub const MODULE_ID: &str = "oms/tool-files";

/// Canonical OMS publisher identifier advertised in `oms-module.toml`.
pub const PUBLISHER_ID: &str = "oms-dev";

/// Semantic package version of `oms-tool-files`.
pub const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default placeholder root handle advertised in static tool descriptors and manifest.
pub const DEFAULT_ROOT_HANDLE: &str = "workspace-root";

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

/// Build a ready-to-serve [`RpcToolServer`] hosting `read_file` and `list_dir`.
pub fn build_rpc_server() -> RpcToolServer {
    let limits = WireLimits::default();
    RpcToolServer::new(handshake_info(&limits))
        .with_limits(limits)
        .with_tool(Arc::new(ReadFileTool))
        .with_tool(Arc::new(ListDirTool))
}

/// Both tools read the workspace, so a later call of the batch that writes to it waits for them.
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
