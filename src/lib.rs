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

use std::sync::Arc;

use async_trait::async_trait;
use base64::Engine as _;
use oms_contracts::{
    ApprovalSeverity, CapabilityEpoch, CapabilitySpec, ConflictFootprint, ContentBlock,
    ContractSlot, FsConstraints, LeaseEpoch, MountMode, PolicyEpoch, RelativeResourcePath,
    ResourceHandleId, SchedulingClass, SpeculationClass, ToolDescriptor, ToolInvocation,
    ToolOutput, TrustClass,
};
use oms_sdk::{
    HostFsListRequest, HostFsReadRequest, RpcToolServer, SdkError, Tool, ToolExecutionContext,
    default_handshake_info,
};
use oms_wire::{WireLimits, proto::HandshakeInfo};
use serde::Deserialize;

/// Canonical OMS module identifier advertised in `oms-module.toml` and RPC `Hello`.
pub const MODULE_ID: &str = "oms/tool-files";

/// Canonical OMS publisher identifier advertised in `oms-module.toml`.
pub const PUBLISHER_ID: &str = "oms-dev";

/// Semantic package version of `oms-tool-files`.
pub const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default placeholder root handle advertised in static tool descriptors and manifest.
pub const DEFAULT_ROOT_HANDLE: &str = "workspace-root";

/// Default byte cap for `read_file` when `max_bytes` is omitted (256 KiB).
pub const DEFAULT_MAX_READ_BYTES: u32 = 256 * 1024;

/// Hard upper bound for a single `read_file` invocation (512 KiB, safely below 1 MiB wire frame cap
/// even after base64/JSON encoding).
pub const MAX_READ_BYTES_CAP: u32 = 512 * 1024;

/// Default maximum directory entries returned by `list_dir` when `max_entries` is omitted.
pub const DEFAULT_MAX_LIST_ENTRIES: u32 = 256;

/// Hard upper bound on directory entries returned by a single `list_dir` invocation.
pub const MAX_LIST_ENTRIES_CAP: u32 = 4096;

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

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadFileInput {
    root_handle: String,
    path: String,
    #[serde(default)]
    max_bytes: Option<u64>,
    #[serde(default)]
    offset: Option<u64>,
}

/// Read-only brokered file reading tool (`read_file`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ReadFileTool;

#[async_trait]
impl Tool for ReadFileTool {
    #[expect(
        clippy::expect_used,
        reason = "DEFAULT_ROOT_HANDLE is a constant valid handle id"
    )]
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: "read_file".to_owned(),
            description: "Read a bounded file relative to an authorized root handle via the OMS Host Capability Broker."
                .to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "root_handle": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Opaque host-authorized root directory handle."
                    },
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Relative slash-separated file path beneath root_handle (no leading '/', no '..', no backslashes)."
                    },
                    "max_bytes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_READ_BYTES_CAP,
                        "description": "Optional maximum number of bytes to read (defaults to 262144, capped at 524288)."
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Optional starting byte offset within the file (defaults to 0)."
                    }
                },
                "required": ["root_handle", "path"]
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: Some(workspace_read()),
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![CapabilitySpec::FsRead {
                root_handle: ResourceHandleId::new(DEFAULT_ROOT_HANDLE)
                    .expect("static root handle must be valid"),
                subpath: None,
                constraints: FsConstraints {
                    max_read_bytes: Some(u64::from(MAX_READ_BYTES_CAP)),
                    allow_list_dir: false,
                    allow_subdirectories: true,
                    allowed_extensions: Vec::new(),
                },
            }],
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "read_file cancelled before execution".into(),
            ));
        }

        let input: ReadFileInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid read_file arguments: {error}"))
            })?;

        let root_handle = ResourceHandleId::new(input.root_handle)?;
        let relative_path = RelativeResourcePath::parse(&input.path)?;
        if relative_path.is_root() {
            return Err(SdkError::InvalidArgument(
                "read_file requires a non-empty relative file path".into(),
            ));
        }

        let max_bytes: u32 = match input.max_bytes {
            None => DEFAULT_MAX_READ_BYTES,
            Some(0) => {
                return Err(SdkError::InvalidArgument(
                    "read_file max_bytes must be >= 1".into(),
                ));
            }
            Some(n) => {
                u32::try_from(n.min(u64::from(MAX_READ_BYTES_CAP))).unwrap_or(MAX_READ_BYTES_CAP)
            }
        };
        let offset = input.offset.unwrap_or(0);

        let (lease_epoch, policy_epoch, capability_epoch) = extract_fencing_epochs(&invocation);

        ctx.progress
            .emit(
                format!(
                    "reading {} via host capability broker",
                    relative_path.as_str()
                ),
                None,
                None,
            )
            .await?;

        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "read_file cancelled before broker host call".into(),
            ));
        }

        let resp = ctx
            .host_caps
            .fs_read(HostFsReadRequest {
                root_handle,
                relative_path: relative_path.clone(),
                offset,
                max_bytes,
                lease_epoch,
                policy_epoch,
                capability_epoch,
            })
            .await?;

        let bytes_read = resp.content.len() as u64;
        let truncated = !resp.eof;

        ctx.progress
            .emit(
                format!("read {bytes_read} bytes from {}", relative_path.as_str()),
                Some(bytes_read),
                Some(resp.total_size),
            )
            .await?;

        let (text, encoding) = match String::from_utf8(resp.content) {
            Ok(utf8) => (utf8, "utf-8"),
            Err(err) => {
                let raw = err.into_bytes();
                let encoded = base64::engine::general_purpose::STANDARD.encode(raw);
                (encoded, "base64")
            }
        };

        let details_json = serde_json::json!({
            "path": relative_path.as_str(),
            "bytes_read": bytes_read,
            "truncated": truncated,
            "total_size_bytes": resp.total_size,
            "encoding": encoding,
            "offset": offset,
        });

        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ListDirInput {
    root_handle: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    max_entries: Option<u32>,
}

/// Read-only brokered directory listing tool (`list_dir`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ListDirTool;

#[async_trait]
impl Tool for ListDirTool {
    #[expect(
        clippy::expect_used,
        reason = "DEFAULT_ROOT_HANDLE is a constant valid handle id"
    )]
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: "list_dir".to_owned(),
            description: "List directory entries relative to an authorized root handle via the OMS Host Capability Broker."
                .to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "root_handle": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Opaque host-authorized root directory handle."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional relative slash-separated directory path beneath root_handle (omit or empty string for root)."
                    },
                    "max_entries": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_LIST_ENTRIES_CAP,
                        "description": "Optional maximum number of entries to return (defaults to 256, capped at 4096)."
                    }
                },
                "required": ["root_handle"]
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: Some(workspace_read()),
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![CapabilitySpec::FsRead {
                root_handle: ResourceHandleId::new(DEFAULT_ROOT_HANDLE)
                    .expect("static root handle must be valid"),
                subpath: None,
                constraints: FsConstraints {
                    max_read_bytes: None,
                    allow_list_dir: true,
                    allow_subdirectories: true,
                    allowed_extensions: Vec::new(),
                },
            }],
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "list_dir cancelled before execution".into(),
            ));
        }

        let input: ListDirInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid list_dir arguments: {error}"))
            })?;

        let root_handle = ResourceHandleId::new(input.root_handle)?;
        let relative_path = match input.path {
            None => RelativeResourcePath::root(),
            Some(raw) => RelativeResourcePath::parse(&raw)?,
        };

        let max_entries = match input.max_entries {
            None => DEFAULT_MAX_LIST_ENTRIES,
            Some(0) => {
                return Err(SdkError::InvalidArgument(
                    "list_dir max_entries must be >= 1".into(),
                ));
            }
            Some(n) => n.min(MAX_LIST_ENTRIES_CAP),
        };

        let (lease_epoch, policy_epoch, capability_epoch) = extract_fencing_epochs(&invocation);
        let display_path = if relative_path.is_root() {
            "."
        } else {
            relative_path.as_str()
        };

        ctx.progress
            .emit(
                format!("listing directory {display_path} via host capability broker"),
                None,
                None,
            )
            .await?;

        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "list_dir cancelled before broker host call".into(),
            ));
        }

        let resp = ctx
            .host_caps
            .fs_list(HostFsListRequest {
                root_handle,
                relative_path: relative_path.clone(),
                max_entries,
                lease_epoch,
                policy_epoch,
                capability_epoch,
            })
            .await?;

        let entry_count = resp.entries.len() as u64;
        ctx.progress
            .emit(
                format!("listed {entry_count} entries in {display_path}"),
                Some(entry_count),
                None,
            )
            .await?;

        let text = resp
            .entries
            .iter()
            .map(|entry| {
                if entry.is_dir {
                    format!("{}/", entry.name)
                } else {
                    format!("{} ({} bytes)", entry.name, entry.byte_size)
                }
            })
            .collect::<Vec<_>>()
            .join("\n");

        let entries_json: Vec<serde_json::Value> = resp
            .entries
            .iter()
            .map(|entry| {
                serde_json::json!({
                    "name": entry.name,
                    "is_dir": entry.is_dir,
                    "byte_size": entry.byte_size,
                })
            })
            .collect();

        let details_json = serde_json::json!({
            "path": relative_path.as_str(),
            "entry_count": resp.entries.len(),
            "truncated": resp.truncated,
            "entries": entries_json,
        });

        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Mutex};

    use oms_contracts::{
        ArtifactDigest, AuthorizationBinding, BranchId, ContentDigest, LogicalCallId, ModuleId,
        ModuleManifest, ModuleTransport, PublisherId, SessionId, ToolProgressUpdate, TurnId,
    };
    use oms_sdk::{
        CancelSignal, HostCapProxy, HostFsDirEntry, HostFsListResponse, HostFsReadResponse,
        ProgressReporter, ProgressSink,
    };

    use super::*;

    struct RecordingProgressSink {
        updates: Mutex<Vec<ToolProgressUpdate>>,
    }

    impl RecordingProgressSink {
        fn new() -> Self {
            Self {
                updates: Mutex::new(Vec::new()),
            }
        }

        fn snapshot(&self) -> Vec<ToolProgressUpdate> {
            self.updates.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl ProgressSink for RecordingProgressSink {
        async fn report(
            &self,
            update: ToolProgressUpdate,
            _chunk: Vec<u8>,
        ) -> Result<(), SdkError> {
            self.updates.lock().unwrap().push(update);
            Ok(())
        }
    }

    struct MockHostProxy {
        allowed_root: ResourceHandleId,
        expected_lease: LeaseEpoch,
        files: BTreeMap<String, Vec<u8>>,
    }

    impl MockHostProxy {
        fn new() -> Self {
            let mut files = BTreeMap::new();
            files.insert("hello.txt".to_owned(), b"Hello, OMS v2!\n".to_vec());
            files.insert("bin/data.bin".to_owned(), vec![0xff, 0x00, 0xfe, 0x42]);
            Self {
                allowed_root: ResourceHandleId::new("workspace-root").unwrap(),
                expected_lease: LeaseEpoch::new(5),
                files,
            }
        }
    }

    #[async_trait]
    impl HostCapProxy for MockHostProxy {
        async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
            if req.root_handle != self.allowed_root {
                return Err(SdkError::CapabilityDenied("unauthorized root".into()));
            }
            if req.lease_epoch != self.expected_lease {
                return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
            }
            let Some(bytes) = self.files.get(req.relative_path.as_str()) else {
                return Err(SdkError::NotFound(req.relative_path.as_str().to_owned()));
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "test mock; offsets are tiny literals"
            )]
            let start = (req.offset as usize).min(bytes.len());
            let end = start
                .saturating_add(req.max_bytes as usize)
                .min(bytes.len());
            Ok(HostFsReadResponse {
                content: bytes[start..end].to_vec(),
                eof: end == bytes.len(),
                total_size: bytes.len() as u64,
            })
        }

        async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
            if req.root_handle != self.allowed_root {
                return Err(SdkError::CapabilityDenied("unauthorized root".into()));
            }
            if req.lease_epoch != self.expected_lease {
                return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
            }
            let entries = vec![
                HostFsDirEntry {
                    name: "bin".to_owned(),
                    is_dir: true,
                    byte_size: 0,
                },
                HostFsDirEntry {
                    name: "hello.txt".to_owned(),
                    is_dir: false,
                    byte_size: 15,
                },
            ];
            let max = req.max_entries as usize;
            let truncated = entries.len() > max;
            Ok(HostFsListResponse {
                entries: entries.into_iter().take(max).collect(),
                truncated,
            })
        }
    }

    fn make_invocation(
        tool_id: &str,
        arguments_json: serde_json::Value,
        lease_epoch: u64,
    ) -> ToolInvocation {
        ToolInvocation {
            logical_call_id: LogicalCallId::new(1),
            tool_id: tool_id.to_owned(),
            arguments_json,
            session_id: SessionId::initial(),
            branch_id: BranchId::initial(),
            turn_id: TurnId::initial(),
            binding: Some(AuthorizationBinding {
                module_digest: ArtifactDigest::sha256_of(b"oms-tool-files"),
                tool_id: tool_id.to_owned(),
                finalized_op_digest: ContentDigest::sha256_of(b"op"),
                resolved_resource_ids: vec![ResourceHandleId::new("workspace-root").unwrap()],
                logical_call_id: LogicalCallId::new(1),
                session_id: SessionId::initial(),
                branch_id: BranchId::initial(),
                lease_epoch: LeaseEpoch::new(lease_epoch),
                policy_epoch: PolicyEpoch::initial(),
                capability_epoch: CapabilityEpoch::initial(),
            }),
            granted_capabilities: Vec::new(),
        }
    }

    #[test]
    fn manifest_parses_and_validates() {
        let manifest = ModuleManifest::from_toml_str(module_manifest_toml())
            .expect("oms-module.toml must parse and validate");
        assert_eq!(manifest.module_id, ModuleId::new("oms/tool-files").unwrap());
        assert_eq!(manifest.publisher_id, PublisherId::new("oms-dev").unwrap());
        assert_eq!(
            manifest.module_package_version,
            semver::Version::new(0, 1, 0)
        );
        assert_eq!(manifest.trust_class, TrustClass::ConfinedNative);
        assert_eq!(manifest.transport, ModuleTransport::NativeRpcStdio);
        assert_eq!(manifest.interfaces.len(), 1);
        let iface = &manifest.interfaces[0];
        assert_eq!(iface.slot, ContractSlot::Tool);
        assert!(iface.version_range.matches(&semver::Version::new(0, 1, 0)));
        assert_eq!(iface.capabilities.len(), 1);
        match &iface.capabilities[0] {
            CapabilitySpec::FsRead {
                root_handle,
                constraints,
                ..
            } => {
                assert_eq!(root_handle.as_str(), "workspace-root");
                assert!(constraints.allow_list_dir);
                assert!(constraints.allow_subdirectories);
                assert_eq!(constraints.max_read_bytes, Some(524_288));
            }
            other => panic!("expected FsRead capability, got {other:?}"),
        }

        let roundtrip = manifest.to_toml_string().expect("serialize manifest");
        let reparsed = ModuleManifest::from_toml_str(&roundtrip).expect("reparse manifest");
        assert_eq!(manifest, reparsed);
    }

    #[tokio::test]
    async fn read_file_utf8_base64_and_truncation() {
        let proxy = Arc::new(MockHostProxy::new());
        let sink = Arc::new(RecordingProgressSink::new());

        // 1. UTF-8 read
        let ctx = ToolExecutionContext {
            host_caps: proxy.clone(),
            progress: ProgressReporter::new(LogicalCallId::new(1), sink.clone()),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let out = ReadFileTool
            .execute(
                make_invocation(
                    "read_file",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "path": "hello.txt"
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect("utf-8 read_file must succeed");

        assert!(!out.is_error);
        assert_eq!(
            out.content_blocks,
            vec![ContentBlock::Text {
                text: "Hello, OMS v2!\n".to_owned()
            }]
        );
        assert_eq!(out.details_json["path"], "hello.txt");
        assert_eq!(out.details_json["bytes_read"], 15);
        assert_eq!(out.details_json["truncated"], false);
        assert_eq!(out.details_json["total_size_bytes"], 15);
        assert_eq!(out.details_json["encoding"], "utf-8");
        assert!(sink.snapshot().len() >= 2, "must emit progress updates");

        // 2. Truncated UTF-8 read
        let ctx = ToolExecutionContext {
            host_caps: proxy.clone(),
            progress: ProgressReporter::noop(LogicalCallId::new(2)),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let out_trunc = ReadFileTool
            .execute(
                make_invocation(
                    "read_file",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "path": "hello.txt",
                        "max_bytes": 5
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect("truncated read must succeed");
        assert_eq!(
            out_trunc.content_blocks,
            vec![ContentBlock::Text {
                text: "Hello".to_owned()
            }]
        );
        assert_eq!(out_trunc.details_json["bytes_read"], 5);
        assert_eq!(out_trunc.details_json["truncated"], true);
        assert_eq!(out_trunc.details_json["total_size_bytes"], 15);

        // 3. Binary (non-UTF-8) -> base64 fallback
        let ctx = ToolExecutionContext {
            host_caps: proxy,
            progress: ProgressReporter::noop(LogicalCallId::new(3)),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let out_bin = ReadFileTool
            .execute(
                make_invocation(
                    "read_file",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "path": "bin/data.bin"
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect("binary read must succeed with base64");
        assert_eq!(out_bin.details_json["encoding"], "base64");
        assert_eq!(out_bin.details_json["bytes_read"], 4);
        assert_eq!(
            out_bin.content_blocks,
            vec![ContentBlock::Text {
                text: base64::engine::general_purpose::STANDARD.encode([0xff, 0x00, 0xfe, 0x42])
            }]
        );
    }

    #[tokio::test]
    async fn read_file_and_list_dir_reject_traversal_and_invalid_args() {
        let proxy = Arc::new(MockHostProxy::new());

        for bad_path in ["../secret.txt", "/etc/passwd", "a/../b", "a\\b", ""] {
            let ctx = ToolExecutionContext {
                host_caps: proxy.clone(),
                progress: ProgressReporter::noop(LogicalCallId::new(1)),
                cancel: CancelSignal::never(),
                earlier_settled: oms_sdk::EarlierSettled::default(),
            };
            let err = ReadFileTool
                .execute(
                    make_invocation(
                        "read_file",
                        serde_json::json!({
                            "root_handle": "workspace-root",
                            "path": bad_path
                        }),
                        5,
                    ),
                    ctx,
                )
                .await
                .expect_err("invalid path must fail");
            assert!(
                matches!(err, SdkError::Contract(_) | SdkError::InvalidArgument(_)),
                "unexpected error for {bad_path:?}: {err:?}"
            );
        }

        // list_dir accepts omitted path and empty string, rejects traversal
        let ctx = ToolExecutionContext {
            host_caps: proxy.clone(),
            progress: ProgressReporter::noop(LogicalCallId::new(2)),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let listed = ListDirTool
            .execute(
                make_invocation(
                    "list_dir",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "max_entries": 1
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect("list_dir on root must succeed");
        assert_eq!(listed.details_json["entry_count"], 1);
        assert_eq!(listed.details_json["truncated"], true);

        let ctx = ToolExecutionContext {
            host_caps: proxy,
            progress: ProgressReporter::noop(LogicalCallId::new(3)),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let err = ListDirTool
            .execute(
                make_invocation(
                    "list_dir",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "path": "../secret"
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect_err("list_dir traversal must fail");
        assert!(matches!(err, SdkError::Contract(_)));
    }

    #[test]
    fn both_tools_tell_that_they_read_the_workspace() {
        for descriptor in [ReadFileTool.descriptor(), ListDirTool.descriptor()] {
            let footprint = descriptor.conflict_footprint.unwrap();
            assert_eq!(footprint.read_resources[0].as_str(), DEFAULT_ROOT_HANDLE);
            assert_eq!(footprint.write_resources, []);
        }
    }
}
