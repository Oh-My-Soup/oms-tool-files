//! End-to-end integration tests for `oms-tool-files` running inside real Linux OS
//! confinement (`oms-confinement` Landlock + seccomp-BPF + rlimits + FD/env hygiene)
//! over Protobuf stdio RPC (`oms-sdk::RpcToolClient` + `oms-platform-fs-safe::ConfinedRoot`).
//!
//! Verifies RFC-0001 v5 Phase 1C, Scenario 7 (Dual Denial: Broker + OS Confinement),
//! and Scenario 9 (Mid-Invocation `HostCall` Callback over Duplex Stdio RPC).

#![forbid(unsafe_code)]
#![allow(clippy::let_underscore_must_use, reason = "test code")]

use std::{
    fs,
    io::{Read, Seek, SeekFrom},
    os::unix::fs::symlink,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use base64::Engine as _;
use oms_confinement::{ConfinementPolicy, StdioConfig, spawn_confined, spawn_confined_with_stdio};
use oms_contracts::{
    ApprovalSeverity, ArtifactDigest, AuthorizationBinding, BranchId, CapabilityEpoch,
    CapabilitySpec, ConnectionEpoch, ContentBlock, ContentDigest, ContractSlot, FsConstraints,
    LeaseEpoch, LogicalCallId, MountMode, PolicyEpoch, ResourceHandleId, SchedulingClass,
    SessionId, ToolInvocation, TrustClass, TurnId,
};
use oms_platform_fs_safe::{ConfinedRoot, EntryKind, FsSafeError};
use oms_sdk::{
    HostCapProxy, HostFsDirEntry, HostFsListRequest, HostFsListResponse, HostFsReadRequest,
    HostFsReadResponse, RpcToolClient, SdkError, ToolStreamEvent, default_handshake_info,
};
use oms_wire::{WireDeadlines, WireLimits};
use tokio::io::AsyncReadExt;

fn tool_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_oms-tool-files"))
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "oms-tool-files-e2e-{prefix}-{}-{nanos}-{n}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn map_fs_safe_error(err: FsSafeError) -> SdkError {
    match err {
        FsSafeError::PathTraversal { .. }
        | FsSafeError::AbsolutePathNotAllowed { .. }
        | FsSafeError::SymlinkBlocked { .. }
        | FsSafeError::PathEscape { .. }
        | FsSafeError::PermissionDenied { .. }
        | FsSafeError::ReservedMetadataPath { .. } => SdkError::CapabilityDenied(err.to_string()),
        FsSafeError::NotFound { .. } => SdkError::NotFound(err.to_string()),
        FsSafeError::InvalidPath { .. }
        | FsSafeError::NotARegularFile { .. }
        | FsSafeError::NotADirectory { .. } => SdkError::InvalidArgument(err.to_string()),
        other => SdkError::Internal(other.to_string()),
    }
}

/// Host Capability Broker proxy backed by `oms_platform_fs_safe::ConfinedRoot`.
///
/// Enforces allowed `root_handle` and monotonic `lease_epoch`/`policy_epoch`/
/// `capability_epoch` checks before delegating to kernel-enforced `openat2` I/O.
struct BrokerHostCapProxy {
    allowed_root_handle: ResourceHandleId,
    confined_root: ConfinedRoot,
    expected_lease_epoch: LeaseEpoch,
    expected_policy_epoch: PolicyEpoch,
    expected_capability_epoch: CapabilityEpoch,
    fs_read_calls: AtomicU64,
    fs_list_calls: AtomicU64,
    denied_calls: AtomicU64,
}

impl BrokerHostCapProxy {
    fn new(
        allowed_root_handle: &str,
        root_dir: &Path,
        expected_lease_epoch: LeaseEpoch,
        expected_policy_epoch: PolicyEpoch,
        expected_capability_epoch: CapabilityEpoch,
    ) -> Self {
        Self {
            allowed_root_handle: ResourceHandleId::new(allowed_root_handle)
                .expect("valid root handle"),
            confined_root: ConfinedRoot::open(root_dir).expect("open confined root"),
            expected_lease_epoch,
            expected_policy_epoch,
            expected_capability_epoch,
            fs_read_calls: AtomicU64::new(0),
            fs_list_calls: AtomicU64::new(0),
            denied_calls: AtomicU64::new(0),
        }
    }

    fn validate_authority(
        &self,
        root_handle: &ResourceHandleId,
        lease_epoch: LeaseEpoch,
        policy_epoch: PolicyEpoch,
        capability_epoch: CapabilityEpoch,
    ) -> Result<(), SdkError> {
        if root_handle != &self.allowed_root_handle {
            self.denied_calls.fetch_add(1, Ordering::Relaxed);
            return Err(SdkError::CapabilityDenied(format!(
                "unauthorized root_handle `{root_handle}` (expected `{}`)",
                self.allowed_root_handle
            )));
        }
        if lease_epoch != self.expected_lease_epoch {
            self.denied_calls.fetch_add(1, Ordering::Relaxed);
            return Err(SdkError::StaleEpoch(format!(
                "stale lease_epoch: expected {}, got {lease_epoch}",
                self.expected_lease_epoch
            )));
        }
        if policy_epoch != self.expected_policy_epoch {
            self.denied_calls.fetch_add(1, Ordering::Relaxed);
            return Err(SdkError::StaleEpoch(format!(
                "stale policy_epoch: expected {}, got {policy_epoch}",
                self.expected_policy_epoch
            )));
        }
        if capability_epoch != self.expected_capability_epoch {
            self.denied_calls.fetch_add(1, Ordering::Relaxed);
            return Err(SdkError::StaleEpoch(format!(
                "stale capability_epoch: expected {}, got {capability_epoch}",
                self.expected_capability_epoch
            )));
        }
        Ok(())
    }
}

#[async_trait]
impl HostCapProxy for BrokerHostCapProxy {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        self.fs_read_calls.fetch_add(1, Ordering::Relaxed);
        self.validate_authority(
            &req.root_handle,
            req.lease_epoch,
            req.policy_epoch,
            req.capability_epoch,
        )?;

        let max_bytes = req.max_bytes as usize;
        let rel = req.relative_path.as_str();

        if req.offset == 0 {
            let bounded = self
                .confined_root
                .read_file_bounded(rel, max_bytes)
                .map_err(|err| {
                    let mapped = map_fs_safe_error(err);
                    if matches!(mapped, SdkError::CapabilityDenied(_)) {
                        self.denied_calls.fetch_add(1, Ordering::Relaxed);
                    }
                    mapped
                })?;

            return Ok(HostFsReadResponse {
                content: bounded.bytes,
                eof: !bounded.truncated,
                total_size: bounded.total_size_bytes,
            });
        }

        let mut file = self.confined_root.open_file_readonly(rel).map_err(|err| {
            let mapped = map_fs_safe_error(err);
            if matches!(mapped, SdkError::CapabilityDenied(_)) {
                self.denied_calls.fetch_add(1, Ordering::Relaxed);
            }
            mapped
        })?;
        let total_size = file
            .metadata()
            .map_err(|error| SdkError::Internal(format!("stat file failed: {error}")))?
            .len();
        file.seek(SeekFrom::Start(req.offset))
            .map_err(|error| SdkError::Internal(format!("seek failed: {error}")))?;

        let read_cap = (max_bytes as u64).saturating_add(1);
        let mut buf = Vec::new();
        file.take(read_cap)
            .read_to_end(&mut buf)
            .map_err(|error| SdkError::Internal(format!("read failed: {error}")))?;
        let truncated = buf.len() > max_bytes;
        if truncated {
            buf.truncate(max_bytes);
        }

        Ok(HostFsReadResponse {
            content: buf,
            eof: !truncated,
            total_size,
        })
    }

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        self.fs_list_calls.fetch_add(1, Ordering::Relaxed);
        self.validate_authority(
            &req.root_handle,
            req.lease_epoch,
            req.policy_epoch,
            req.capability_epoch,
        )?;

        let page = self
            .confined_root
            .list_dir_page_bounded(req.relative_path.as_str(), req.max_entries as usize)
            .map_err(|err| {
                let mapped = map_fs_safe_error(err);
                if matches!(mapped, SdkError::CapabilityDenied(_)) {
                    self.denied_calls.fetch_add(1, Ordering::Relaxed);
                }
                mapped
            })?;

        let entries = page
            .entries
            .into_iter()
            .map(|entry| HostFsDirEntry {
                name: entry.name,
                is_dir: entry.kind == EntryKind::Directory,
                byte_size: entry.size_bytes.unwrap_or(0),
            })
            .collect();

        Ok(HostFsListResponse {
            entries,
            truncated: page.truncated,
        })
    }
}

fn zero_fs_policy(domain: &str) -> ConfinementPolicy {
    let policy = ConfinementPolicy::new(tool_bin(), domain);
    // Explicitly enforce zero direct workspace filesystem visibility, no network, no subprocesses.
    assert_eq!(policy.read_only_paths, [] as [PathBuf; 0]);
    assert_eq!(policy.read_write_paths, [] as [PathBuf; 0]);
    assert!(!policy.allow_network);
    assert!(!policy.allow_subprocess);
    policy
}

fn host_handshake(limits: &WireLimits) -> oms_wire::proto::HandshakeInfo {
    default_handshake_info(
        "oms-runtime-e2e",
        "0.1.0",
        TrustClass::TrustedStatic,
        &[ContractSlot::Tool],
        limits,
    )
}

fn build_invocation(
    call_id: u64,
    tool_id: &str,
    arguments_json: serde_json::Value,
    lease_epoch: u64,
) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::new(call_id),
        tool_id: tool_id.to_owned(),
        arguments_json,
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: Some(AuthorizationBinding {
            module_digest: ArtifactDigest::sha256_of(b"oms-tool-files-e2e"),
            tool_id: tool_id.to_owned(),
            finalized_op_digest: ContentDigest::sha256_of(b"finalized-op"),
            resolved_resource_ids: vec![ResourceHandleId::new("workspace-root").unwrap()],
            logical_call_id: LogicalCallId::new(call_id),
            session_id: SessionId::initial(),
            branch_id: BranchId::initial(),
            lease_epoch: LeaseEpoch::new(lease_epoch),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }),
        granted_capabilities: vec![CapabilitySpec::FsRead {
            root_handle: ResourceHandleId::new("workspace-root").unwrap(),
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes: Some(512 * 1024),
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        }],
    }
}

async fn wait_until_pid_absent(pid: u32) -> bool {
    let proc_status = format!("/proc/{pid}/status");
    for _ in 0..50 {
        if !Path::new(&proc_status).exists() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    !Path::new(&proc_status).exists()
}

// ============================================================================
// TEST 1: Authorized Brokered Read & List (Scenario 9)
// ============================================================================

#[tokio::test]
async fn test_1_authorized_brokered_read_and_list() {
    let allowed = TempDir::new("allowed-t1");
    let nested = allowed.path().join("nested");
    fs::create_dir_all(&nested).expect("create nested dir");

    let readme_content = "Hello from confined OMS v2 brokered filesystem!\nLine 2.\n";
    fs::write(allowed.path().join("README.md"), readme_content).expect("write README.md");

    let notes_content = "0123456789abcdefghijklmnopqrstuvwxyz";
    fs::write(nested.join("notes.txt"), notes_content).expect("write nested/notes.txt");

    let binary_bytes: Vec<u8> = vec![0x89, 0x50, 0x4e, 0x47, 0xff, 0x00, 0xfe, 0x10];
    fs::write(allowed.path().join("binary.dat"), &binary_bytes).expect("write binary.dat");

    let policy = zero_fs_policy("domain-e2e-test-1");
    let connection_epoch = ConnectionEpoch::new(7);

    let mut child = spawn_confined(&policy, ["--connection-epoch", "7"])
        .expect("spawn confined oms-tool-files");
    let applied = child.applied_confinement();
    assert!(applied.landlock_abi_version >= 1);
    assert!(applied.seccomp_installed);
    assert!(applied.no_new_privs);
    assert!(applied.pdeathsig_installed);
    assert!(!applied.allow_network);
    assert!(!applied.allow_subprocess);

    let broker = Arc::new(BrokerHostCapProxy::new(
        "workspace-root",
        allowed.path(),
        LeaseEpoch::new(42),
        PolicyEpoch::initial(),
        CapabilityEpoch::initial(),
    ));
    let limits = WireLimits::default();
    let client = RpcToolClient::from_child(
        child.inner_mut(),
        connection_epoch,
        host_handshake(&limits),
        broker.clone(),
        limits,
        WireDeadlines::default(),
    )
    .await
    .expect("RpcToolClient::from_child handshake must succeed");

    assert_eq!(client.peer_info().module_id, "oms/tool-files");
    assert_eq!(client.peer_info().module_version, "0.1.0");

    // 1. list_tools returns read_file & list_dir with proper descriptors
    let tools = client.list_tools().await.expect("list_tools must succeed");
    let tool_ids: Vec<&str> = tools.iter().map(|tool| tool.tool_id.as_str()).collect();
    assert_eq!(tool_ids, vec!["list_dir", "read_file"]);
    for desc in &tools {
        assert_eq!(desc.scheduling_class, SchedulingClass::Read);
        assert_eq!(desc.approval_severity, ApprovalSeverity::Low);
        assert_eq!(desc.mount_mode, MountMode::TopLevel);
        assert!(
            desc.required_capabilities
                .iter()
                .any(|cap| matches!(cap, CapabilitySpec::FsRead { .. }))
        );
    }

    // 2. Streaming read_file on README.md proves progress + mid-invocation HostCall callback
    let mut stream = client
        .invoke_tool_streaming(build_invocation(
            1,
            "read_file",
            serde_json::json!({
                "root_handle": "workspace-root",
                "path": "README.md"
            }),
            42,
        ))
        .await
        .expect("invoke_tool_streaming must open");

    let mut progress_count = 0usize;
    let mut terminal_output = None;
    while let Some(ev) = stream.next_event().await {
        match ev {
            ToolStreamEvent::Progress { update, .. } => {
                assert_eq!(update.logical_call_id, LogicalCallId::new(1));
                progress_count += 1;
            }
            ToolStreamEvent::Terminal(res) => {
                terminal_output = Some(res.expect("read_file must succeed"));
                break;
            }
        }
    }
    assert!(
        progress_count >= 1,
        "read_file must emit at least one streaming progress update"
    );
    let output = terminal_output.expect("must receive terminal ToolOutput");
    assert!(!output.is_error);
    assert_eq!(
        output.content_blocks,
        vec![ContentBlock::Text {
            text: readme_content.to_owned()
        }]
    );
    assert_eq!(output.details_json["path"], "README.md");
    assert_eq!(
        output.details_json["bytes_read"],
        readme_content.len() as u64
    );
    assert_eq!(output.details_json["truncated"], false);
    assert_eq!(
        output.details_json["total_size_bytes"],
        readme_content.len() as u64
    );
    assert_eq!(output.details_json["encoding"], "utf-8");

    // 3. Truncated read_file on nested/notes.txt
    let truncated_out = client
        .invoke_tool(build_invocation(
            2,
            "read_file",
            serde_json::json!({
                "root_handle": "workspace-root",
                "path": "nested/notes.txt",
                "max_bytes": 10
            }),
            42,
        ))
        .await
        .expect("truncated read_file must succeed");
    assert_eq!(
        truncated_out.content_blocks,
        vec![ContentBlock::Text {
            text: "0123456789".to_owned()
        }]
    );
    assert_eq!(truncated_out.details_json["bytes_read"], 10);
    assert_eq!(truncated_out.details_json["truncated"], true);
    assert_eq!(
        truncated_out.details_json["total_size_bytes"],
        notes_content.len() as u64
    );

    // 3b. Offset read_file on nested/notes.txt
    let offset_out = client
        .invoke_tool(build_invocation(
            20,
            "read_file",
            serde_json::json!({
                "root_handle": "workspace-root",
                "path": "nested/notes.txt",
                "offset": 10,
                "max_bytes": 5
            }),
            42,
        ))
        .await
        .expect("offset read_file must succeed");
    assert_eq!(
        offset_out.content_blocks,
        vec![ContentBlock::Text {
            text: "abcde".to_owned()
        }]
    );
    assert_eq!(offset_out.details_json["bytes_read"], 5);
    assert_eq!(offset_out.details_json["offset"], 10);
    assert_eq!(offset_out.details_json["truncated"], true);

    // 4. Binary file read falls back to standard base64
    let bin_out = client
        .invoke_tool(build_invocation(
            3,
            "read_file",
            serde_json::json!({
                "root_handle": "workspace-root",
                "path": "binary.dat"
            }),
            42,
        ))
        .await
        .expect("binary read_file must succeed");
    assert_eq!(bin_out.details_json["encoding"], "base64");
    assert_eq!(
        bin_out.details_json["bytes_read"],
        binary_bytes.len() as u64
    );
    match &bin_out.content_blocks[0] {
        ContentBlock::Text { text } => {
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(text)
                .expect("valid base64 output");
            assert_eq!(decoded, binary_bytes);
        }
        other => panic!("expected Text block, got {other:?}"),
    }

    // 5. list_dir on root and on nested subdir
    let root_list = client
        .invoke_tool(build_invocation(
            4,
            "list_dir",
            serde_json::json!({
                "root_handle": "workspace-root"
            }),
            42,
        ))
        .await
        .expect("list_dir on root must succeed");
    assert_eq!(root_list.details_json["path"], "");
    assert_eq!(root_list.details_json["entry_count"], 3);
    assert_eq!(root_list.details_json["truncated"], false);
    let root_names: Vec<&str> = root_list.details_json["entries"]
        .as_array()
        .expect("entries array")
        .iter()
        .map(|entry| entry["name"].as_str().unwrap())
        .collect();
    assert_eq!(root_names, vec!["README.md", "binary.dat", "nested"]);

    let nested_list = client
        .invoke_tool(build_invocation(
            5,
            "list_dir",
            serde_json::json!({
                "root_handle": "workspace-root",
                "path": "nested"
            }),
            42,
        ))
        .await
        .expect("list_dir on nested must succeed");
    assert_eq!(nested_list.details_json["path"], "nested");
    assert_eq!(nested_list.details_json["entry_count"], 1);
    assert_eq!(nested_list.details_json["entries"][0]["name"], "notes.txt");
    assert_eq!(nested_list.details_json["entries"][0]["is_dir"], false);

    // Confirm mid-invocation HostCall callbacks actually executed on the broker!
    assert_eq!(broker.fs_read_calls.load(Ordering::Relaxed), 4);
    assert_eq!(broker.fs_list_calls.load(Ordering::Relaxed), 2);
    assert_eq!(broker.denied_calls.load(Ordering::Relaxed), 0);

    client.shutdown();
    drop(client);
    let status = tokio::time::timeout(Duration::from_secs(5), child.wait())
        .await
        .expect("child exits cleanly after shutdown")
        .expect("wait child");
    assert!(status.success(), "expected clean exit, got {status}");
}

// ============================================================================
// TEST 2: Scenario 7 — Dual Denial (Broker + OS Confinement)
// ============================================================================

#[tokio::test]
async fn test_2_scenario_7_dual_denial_broker_and_os_confinement() {
    let allowed = TempDir::new("allowed-s7");
    let secret = TempDir::new("secret-s7");

    let allowed_file = allowed.path().join("allowed.txt");
    fs::write(&allowed_file, "authorized content").expect("write allowed.txt");

    let secret_file = secret.path().join("secret.txt");
    fs::write(&secret_file, "TOP_SECRET_CREDENTIAL_MATERIAL").expect("write secret.txt");

    // Place a symlink inside allowed_root pointing outside to secret.txt to exercise
    // kernel openat2(RESOLVE_NO_SYMLINKS | RESOLVE_BENEATH) broker denial as well.
    let escape_symlink = allowed.path().join("escape_link");
    symlink(&secret_file, &escape_symlink).expect("create escape symlink");

    // Shared fail-closed ConfinementPolicy: EMPTY read_only_paths, no network, no subprocesses.
    let policy = zero_fs_policy("domain-e2e-scenario-7");

    // ------------------------------------------------------------------------
    // Part (a): Host Capability Broker & Contract Denials
    // ------------------------------------------------------------------------
    {
        let mut child = spawn_confined(&policy, std::iter::empty::<&str>())
            .expect("spawn confined oms-tool-files");

        let broker = Arc::new(BrokerHostCapProxy::new(
            "workspace-root",
            allowed.path(),
            LeaseEpoch::new(10),
            PolicyEpoch::initial(),
            CapabilityEpoch::initial(),
        ));
        let limits = WireLimits::default();
        let client = RpcToolClient::from_child(
            child.inner_mut(),
            ConnectionEpoch::initial(),
            host_handshake(&limits),
            broker.clone(),
            limits,
            WireDeadlines::default(),
        )
        .await
        .expect("connect to confined oms-tool-files");

        // (a1) Parent traversal `../secret.txt` rejected by RelativeResourcePath contract!
        let err_traversal = client
            .invoke_tool(build_invocation(
                1,
                "read_file",
                serde_json::json!({
                    "root_handle": "workspace-root",
                    "path": "../secret.txt"
                }),
                10,
            ))
            .await
            .expect_err("../secret.txt must be denied");
        assert!(
            matches!(
                err_traversal,
                SdkError::InvalidArgument(_) | SdkError::CapabilityDenied(_)
            ),
            "expected InvalidArgument or CapabilityDenied for ../secret.txt, got {err_traversal:?}"
        );

        // (a2) Symlink escape inside allowed_root -> reaches broker ConfinedRoot, denied!
        let err_symlink = client
            .invoke_tool(build_invocation(
                2,
                "read_file",
                serde_json::json!({
                    "root_handle": "workspace-root",
                    "path": "escape_link"
                }),
                10,
            ))
            .await
            .expect_err("symlink escape must be denied by broker ConfinedRoot");
        assert!(
            matches!(err_symlink, SdkError::CapabilityDenied(_)),
            "expected CapabilityDenied for symlink escape, got {err_symlink:?}"
        );

        // (a3) Unauthorized root_handle -> denied by Host Capability Broker!
        let err_root = client
            .invoke_tool(build_invocation(
                3,
                "read_file",
                serde_json::json!({
                    "root_handle": "unauthorized-secret-root",
                    "path": "allowed.txt"
                }),
                10,
            ))
            .await
            .expect_err("unauthorized root_handle must be denied by broker");
        assert!(
            matches!(err_root, SdkError::CapabilityDenied(_)),
            "expected CapabilityDenied for unauthorized root_handle, got {err_root:?}"
        );

        // (a4) Stale lease_epoch (9 vs live 10) -> denied by Host Capability Broker!
        let err_stale_read = client
            .invoke_tool(build_invocation(
                4,
                "read_file",
                serde_json::json!({
                    "root_handle": "workspace-root",
                    "path": "allowed.txt"
                }),
                9,
            ))
            .await
            .expect_err("stale lease_epoch must be denied by broker");
        assert!(
            matches!(
                err_stale_read,
                SdkError::CapabilityDenied(ref msg)
                    if msg.contains("stale authorization epoch") && !msg.contains("10")
            ),
            "expected scrubbed CapabilityDenied with stale authorization epoch and zero live-epoch oracle, got {err_stale_read:?}"
        );

        // (a5) list_dir with unauthorized root_handle & stale lease_epoch -> denied by broker!
        let err_list_root = client
            .invoke_tool(build_invocation(
                5,
                "list_dir",
                serde_json::json!({
                    "root_handle": "unauthorized-root"
                }),
                10,
            ))
            .await
            .expect_err("list_dir with unauthorized root_handle must be denied");
        assert!(matches!(err_list_root, SdkError::CapabilityDenied(_)));

        let err_list_stale = client
            .invoke_tool(build_invocation(
                6,
                "list_dir",
                serde_json::json!({
                    "root_handle": "workspace-root"
                }),
                8,
            ))
            .await
            .expect_err("list_dir with stale lease_epoch must be denied");
        assert!(matches!(err_list_stale, SdkError::CapabilityDenied(_)));

        // Verify host-side defense-in-depth: 2x unauthorized-root denials are blocked at the
        // `RpcToolClient` grant boundary (C1) before reaching `HostCapProxy`, while symlink +
        // 2x stale-epoch denials (3 total) are enforced inside the broker itself.
        assert_eq!(broker.denied_calls.load(Ordering::Relaxed), 3);

        client.shutdown();
        drop(client);
        let _ = child.kill_tree().await;
    }

    // ------------------------------------------------------------------------
    // Part (b): OS Confinement Denial (Linux Landlock EACCES)
    // ------------------------------------------------------------------------
    // Even if a buggy or malicious tool bypasses the Host Capability Broker and calls
    // std::fs::read_to_string directly, Linux Landlock blocks direct reads with EACCES (13)!
    for target in [&secret_file, &allowed_file] {
        let target_str = target.to_str().expect("utf-8 temp path");
        let mut probe = spawn_confined_with_stdio(
            &policy,
            ["--probe-direct-read", target_str],
            StdioConfig::NullStdinPipedOutputs,
        )
        .expect("spawn confined --probe-direct-read");

        let mut stdout_str = String::new();
        let mut stderr_str = String::new();
        if let Some(mut out) = probe.take_stdout() {
            out.read_to_string(&mut stdout_str)
                .await
                .expect("read probe stdout");
        }
        if let Some(mut err) = probe.take_stderr() {
            err.read_to_string(&mut stderr_str)
                .await
                .expect("read probe stderr");
        }
        let status = probe.wait().await.expect("wait probe");

        assert!(
            !status.success(),
            "direct read of {} MUST fail under Landlock confinement (stdout={stdout_str:?}, stderr={stderr_str:?})",
            target.display()
        );
        assert!(
            stdout_str.is_empty(),
            "secret/file contents must NEVER be read directly; stdout={stdout_str:?}"
        );
        assert!(
            stderr_str.contains("kind=PermissionDenied") && stderr_str.contains("errno=13"),
            "expected OS PermissionDenied (EACCES / errno=13) from Linux Landlock for {}, got stderr={stderr_str:?}",
            target.display()
        );
    }
}

// ============================================================================
// TEST 3: Graceful Shutdown & Process-Group Cleanup
// ============================================================================

#[tokio::test]
async fn test_3_graceful_shutdown_and_process_group_cleanup() {
    let allowed = TempDir::new("allowed-t3");
    let policy = zero_fs_policy("domain-e2e-test-3");

    // 3A: Graceful shutdown via client.shutdown() exits cleanly (code 0), then kill_tree() is idempotent.
    {
        let mut child = spawn_confined(&policy, std::iter::empty::<&str>())
            .expect("spawn confined oms-tool-files for graceful shutdown");
        let pid = child.id().expect("child must have live PID");
        assert_eq!(
            i32::try_from(pid).expect("pid fits i32"),
            child.pgid(),
            "confined child must lead its own process group"
        );

        // Verify OS confinement flags in /proc/<pid>/status from the host side.
        let proc_status =
            fs::read_to_string(format!("/proc/{pid}/status")).expect("read child /proc status");
        assert!(proc_status.contains("NoNewPrivs:\t1"));
        assert!(proc_status.contains("Seccomp:\t2"));

        let broker = Arc::new(BrokerHostCapProxy::new(
            "workspace-root",
            allowed.path(),
            LeaseEpoch::initial(),
            PolicyEpoch::initial(),
            CapabilityEpoch::initial(),
        ));
        let limits = WireLimits::default();
        let client = RpcToolClient::from_child(
            child.inner_mut(),
            ConnectionEpoch::initial(),
            host_handshake(&limits),
            broker,
            limits,
            WireDeadlines::default(),
        )
        .await
        .expect("connect to confined oms-tool-files");

        let tools = client.list_tools().await.expect("list_tools");
        assert_eq!(tools.len(), 2);

        client.shutdown();
        drop(client);

        let wait_status = tokio::time::timeout(Duration::from_secs(5), child.wait())
            .await
            .expect("child must exit promptly after client.shutdown()")
            .expect("wait child");
        assert!(
            wait_status.success(),
            "expected clean exit status 0 after graceful shutdown, got {wait_status}"
        );

        // kill_tree() after graceful reap must be idempotent and report cached status.
        let kill_status = child
            .kill_tree()
            .await
            .expect("idempotent kill_tree after graceful exit");
        assert_eq!(kill_status, wait_status);
        assert!(child.id().is_none());
        assert!(
            wait_until_pid_absent(pid).await,
            "PID {pid} must not remain as an orphan or zombie process"
        );
    }

    // 3B: Immediate client.shutdown() + child.kill_tree() terminates & reaps process group cleanly.
    {
        let mut child = spawn_confined(&policy, std::iter::empty::<&str>())
            .expect("spawn confined oms-tool-files for kill_tree cleanup");
        let pid = child.id().expect("child must have live PID");

        let broker = Arc::new(BrokerHostCapProxy::new(
            "workspace-root",
            allowed.path(),
            LeaseEpoch::initial(),
            PolicyEpoch::initial(),
            CapabilityEpoch::initial(),
        ));
        let limits = WireLimits::default();
        let client = RpcToolClient::from_child(
            child.inner_mut(),
            ConnectionEpoch::initial(),
            host_handshake(&limits),
            broker,
            limits,
            WireDeadlines::default(),
        )
        .await
        .expect("connect to confined oms-tool-files");

        let tools = client.list_tools().await.expect("list_tools");
        assert_eq!(tools.len(), 2);

        client.shutdown();
        let status = tokio::time::timeout(Duration::from_secs(5), child.kill_tree())
            .await
            .expect("kill_tree must complete promptly")
            .expect("kill_tree must succeed");
        drop(client);

        // Repeat kill_tree() to confirm idempotency and zero PID/PGID reuse signaling.
        let status_repeat = child.kill_tree().await.expect("second kill_tree");
        assert_eq!(status, status_repeat);
        assert!(child.id().is_none());
        assert!(
            wait_until_pid_absent(pid).await,
            "PID {pid} must be completely reaped with zero orphan processes"
        );
    }
}
