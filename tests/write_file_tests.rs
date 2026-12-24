//! Integration tests for brokered `write_file` (`write`) tool behavior, guards, and bounds.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, AuthorizationBinding, BranchId, CapabilityEpoch, ContentBlock, ContentDigest,
    LeaseEpoch, LogicalCallId, PolicyEpoch, ResourceHandleId, SessionId, ToolInvocation, TurnId,
};
use oms_sdk::{
    CancelSignal, EarlierSettled, HostCapProxy, HostFsListRequest, HostFsListResponse,
    HostFsReadRequest, HostFsReadResponse, HostFsWriteRequest, HostFsWriteResponse,
    ProgressReporter, SdkError, Tool, ToolExecutionContext,
};
use oms_tool_files::{
    PlanModeWriteGuard, ReadOnlyWriteGuard, WRITE_FILE_TOOL_ID, WRITE_TOOL_ALIAS, WriteFileTool,
    WriteGuard, WriteGuardContext, WriteGuardDecision, compute_hashline_tag, format_hashline_line,
};

struct RecordingWriteProxy {
    allowed_roots: Vec<ResourceHandleId>,
    expected_lease: LeaseEpoch,
    files: Mutex<BTreeMap<String, Vec<u8>>>,
    write_requests: Mutex<Vec<HostFsWriteRequest>>,
}

impl RecordingWriteProxy {
    fn new(allowed_roots: &[&str], expected_lease: u64) -> Self {
        Self {
            allowed_roots: allowed_roots
                .iter()
                .map(|name| ResourceHandleId::new(*name).unwrap())
                .collect(),
            expected_lease: LeaseEpoch::new(expected_lease),
            files: Mutex::new(BTreeMap::new()),
            write_requests: Mutex::new(Vec::new()),
        }
    }

    fn seed(&self, path: &str, content: &[u8]) {
        self.files
            .lock()
            .unwrap()
            .insert(path.to_owned(), content.to_vec());
    }

    fn read_stored(&self, path: &str) -> Option<String> {
        self.files
            .lock()
            .unwrap()
            .get(path)
            .map(|bytes| String::from_utf8(bytes.clone()).unwrap())
    }

    fn write_count(&self) -> usize {
        self.write_requests.lock().unwrap().len()
    }
}

#[async_trait]
impl HostCapProxy for RecordingWriteProxy {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        if !self.allowed_roots.contains(&req.root_handle) {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        let guard = self.files.lock().unwrap();
        let Some(bytes) = guard.get(req.relative_path.as_str()) else {
            return Err(SdkError::NotFound(req.relative_path.as_str().to_owned()));
        };
        let start = usize::try_from(req.offset)
            .unwrap_or(bytes.len())
            .min(bytes.len());
        let end = start
            .saturating_add(req.max_bytes as usize)
            .min(bytes.len());
        Ok(HostFsReadResponse {
            content: bytes[start..end].to_vec(),
            eof: end == bytes.len(),
            total_size: bytes.len() as u64,
        })
    }

    async fn fs_list(&self, _req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        Ok(HostFsListResponse {
            entries: Vec::new(),
            truncated: false,
        })
    }

    async fn fs_write(&self, req: HostFsWriteRequest) -> Result<HostFsWriteResponse, SdkError> {
        if !self.allowed_roots.contains(&req.root_handle) {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        let written = req.content.len() as u64;
        self.files
            .lock()
            .unwrap()
            .insert(req.relative_path.as_str().to_owned(), req.content.clone());
        self.write_requests.lock().unwrap().push(req);
        Ok(HostFsWriteResponse {
            bytes_written: written,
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
            resolved_resource_ids: vec![ResourceHandleId::new("workspace").unwrap()],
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

fn make_ctx(proxy: Arc<dyn HostCapProxy>) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: proxy,
        progress: ProgressReporter::noop(LogicalCallId::new(1)),
        cancel: CancelSignal::never(),
        earlier_settled: EarlierSettled::default(),
    }
}

#[tokio::test]
async fn write_file_creates_and_overwrites_through_host_broker_with_default_workspace_handle() {
    let proxy = Arc::new(RecordingWriteProxy::new(&["workspace"], 7));
    let observed = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
    let obs_clone = Arc::clone(&observed);

    let tool = WriteFileTool::new().with_observer(Arc::new(move |path, text, lines| {
        assert!(lines.is_none());
        obs_clone
            .lock()
            .unwrap()
            .push((path.to_owned(), text.to_owned()));
    }));
    assert_eq!(tool.descriptor().tool_id, WRITE_FILE_TOOL_ID);

    let out = tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "path": "src/new_module.rs",
                    "content": "pub fn answer() -> u32 {\n    42\n}\n"
                }),
                7,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("brokered write_file must succeed");

    assert!(!out.is_error);
    assert_eq!(proxy.write_count(), 1);
    assert_eq!(
        proxy.read_stored("src/new_module.rs").as_deref(),
        Some("pub fn answer() -> u32 {\n    42\n}\n")
    );
    assert_eq!(out.details_json["path"], "src/new_module.rs");
    assert_eq!(out.details_json["bytes_written"], 34);
    assert_eq!(out.details_json["stripped_hashline_prefixes"], false);
    assert_eq!(out.details_json["executable_hint"], false);
    assert_eq!(
        out.details_json["file_hash"],
        compute_hashline_tag("pub fn answer() -> u32 {\n    42\n}\n")
    );

    let seen = observed.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].0, "src/new_module.rs");
}

#[tokio::test]
async fn write_file_supports_write_alias_and_explicit_root_handle() {
    let proxy = Arc::new(RecordingWriteProxy::new(&["custom-root"], 3));
    let tool = WriteFileTool::as_write_alias();
    assert_eq!(tool.descriptor().tool_id, WRITE_TOOL_ALIAS);

    let out = tool
        .execute(
            make_invocation(
                WRITE_TOOL_ALIAS,
                serde_json::json!({
                    "root_handle": "custom-root",
                    "path": "notes.md",
                    "content": "# Hello\n",
                    "create_parents": false,
                    "overwrite": false
                }),
                3,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("explicit root_handle write must succeed");

    assert_eq!(out.details_json["bytes_written"], 8);
    let recorded = proxy.write_requests.lock().unwrap();
    assert_eq!(recorded[0].root_handle.as_str(), "custom-root");
    assert!(!recorded[0].create_parents);
    assert!(!recorded[0].overwrite);
}

#[tokio::test]
async fn write_file_strips_accidental_hashline_pipe_and_numbered_header_prefixes() {
    let proxy = Arc::new(RecordingWriteProxy::new(&["workspace"], 5));
    let tool = WriteFileTool::new();

    // 1. Pasted `N:xxxx|...` hashline rows (as returned by grep/hashline).
    let pasted_pipe = format!(
        "{}\n{}\n{}\n",
        format_hashline_line(1, "fn alpha() {"),
        format_hashline_line(2, ""),
        format_hashline_line(3, "    println!(\"ok\");")
    );
    let out_pipe = tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "path": "src/alpha.rs",
                    "content": pasted_pipe
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("hashline pipe strip must succeed");

    assert_eq!(out_pipe.details_json["stripped_hashline_prefixes"], true);
    assert_eq!(
        proxy.read_stored("src/alpha.rs").as_deref(),
        Some("fn alpha() {\n\n    println!(\"ok\");\n")
    );
    let ContentBlock::Text { ref text } = out_pipe.content_blocks[0] else {
        panic!("expected text block");
    };
    assert!(text.contains("auto-stripped hashline display prefixes"));

    // 2. Pasted `[path#TAG]\n1:...\n2:...` output from `read_file`.
    let pasted_header = "[src/beta.rs#1A2B]\n1:const X: u32 = 1;\n2:const Y: u32 = 2;\n";
    let out_header = tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "path": "src/beta.rs",
                    "content": pasted_header
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("hashline header+number strip must succeed");

    assert_eq!(out_header.details_json["stripped_hashline_prefixes"], true);
    assert_eq!(
        proxy.read_stored("src/beta.rs").as_deref(),
        Some("const X: u32 = 1;\nconst Y: u32 = 2;\n")
    );
}

#[tokio::test]
async fn write_file_preserves_legitimate_yaml_and_numbered_content_without_hashline_evidence() {
    let proxy = Arc::new(RecordingWriteProxy::new(&["workspace"], 5));
    let tool = WriteFileTool::new();

    let yaml = "80: http\n443: https\n8080: alt-http\n";
    let out = tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "path": "ports.yaml",
                    "content": yaml
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("yaml write must succeed");

    assert_eq!(out.details_json["stripped_hashline_prefixes"], false);
    assert_eq!(proxy.read_stored("ports.yaml").as_deref(), Some(yaml));
}

#[tokio::test]
async fn write_file_refuses_incomplete_read_projection_truncation_markers() {
    let proxy = Arc::new(RecordingWriteProxy::new(&["workspace"], 5));
    proxy.seed("src/full.rs", b"line1\nline2\nline3\nline4\n");
    let tool = WriteFileTool::new();

    let truncated_payloads = [
        "line1\nline2\n… (output limit reached; continue with `offset_line: 3`)",
        "line1\n[Showing 1-10 of 200 lines]",
        "line1\n[More lines in src/full.rs. Use read_file to continue]",
        "line1\n[Lines truncated at column 200]",
        "[src/full.rs#1A2B]\n1:line1\n…\n4:line4",
        "1:a1b2|line1\n2-3: …\n4:c3d4|line4",
    ];

    for payload in truncated_payloads {
        let err = tool
            .execute(
                make_invocation(
                    WRITE_FILE_TOOL_ID,
                    serde_json::json!({
                        "path": "src/full.rs",
                        "content": payload
                    }),
                    5,
                ),
                make_ctx(proxy.clone()),
            )
            .await
            .expect_err("incomplete read projection must be refused");
        assert!(
            matches!(err, SdkError::InvalidArgument(ref msg) if msg.contains("incomplete read projection")),
            "expected incomplete read projection error for {payload:?}, got {err:?}"
        );
    }

    assert_eq!(
        proxy.write_count(),
        0,
        "broker fs_write must never be invoked for refused truncation payloads"
    );
    assert_eq!(
        proxy.read_stored("src/full.rs").as_deref(),
        Some("line1\nline2\nline3\nline4\n")
    );
}

#[tokio::test]
async fn write_file_blocks_auto_generated_filenames_and_existing_generated_headers() {
    let proxy = Arc::new(RecordingWriteProxy::new(&["workspace"], 5));
    proxy.seed(
        "src/db_queries.rs",
        b"// Code generated by sqlc. DO NOT EDIT.\npub struct Row;\n",
    );
    proxy.seed(
        "src/schema.ts",
        b"/* @generated */\nexport type Schema = {};\n",
    );
    let tool = WriteFileTool::new();

    for generated_path in [
        "pkg/zz_generated.deepcopy.go",
        "proto/service_pb2.py",
        "api/client.gen.ts",
        "src/db_queries.rs",
        "src/schema.ts",
    ] {
        let err = tool
            .execute(
                make_invocation(
                    WRITE_FILE_TOOL_ID,
                    serde_json::json!({
                        "path": generated_path,
                        "content": "// hand edited\n"
                    }),
                    5,
                ),
                make_ctx(proxy.clone()),
            )
            .await
            .expect_err("auto-generated file must be blocked");
        assert!(
            matches!(err, SdkError::CapabilityDenied(ref msg) if msg.contains("auto-generated")),
            "expected auto-generated denial for {generated_path}, got {err:?}"
        );
    }

    assert_eq!(proxy.write_count(), 0);

    // Explicit opt-out allows regeneration tooling to overwrite.
    let permissive = WriteFileTool::new().with_auto_generated_guard(false);
    permissive
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "path": "src/db_queries.rs",
                    "content": "// regenerated\n"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("disabling auto-generated guard permits overwrite");
    assert_eq!(proxy.write_count(), 1);
}

struct RejectExtensionGuard {
    blocked_ext: &'static str,
}

impl WriteGuard for RejectExtensionGuard {
    fn check_write(&self, ctx: &WriteGuardContext) -> WriteGuardDecision {
        if ctx.relative_path.as_str().ends_with(self.blocked_ext) {
            WriteGuardDecision::Deny(format!("blocked extension `{}`", self.blocked_ext))
        } else {
            WriteGuardDecision::Allow
        }
    }
}

#[tokio::test]
async fn write_file_enforces_plan_mode_and_read_only_guard_hooks() {
    let proxy = Arc::new(RecordingWriteProxy::new(&["workspace", "local"], 5));

    let plan_guard = Arc::new(
        PlanModeWriteGuard::new(true)
            .with_allowed_root_handle(ResourceHandleId::new("local").unwrap())
            .with_allowed_path_prefix("plans"),
    );
    let plan_tool = WriteFileTool::new().with_write_guard(plan_guard);

    // Working-tree path is blocked.
    let denied = plan_tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "path": "src/lib.rs",
                    "content": "pub fn nope() {}\n"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("plan mode must block working-tree writes");
    assert!(matches!(denied, SdkError::CapabilityDenied(ref msg) if msg.contains("Plan mode")));

    // Sibling prefix `plans_evil/` must NOT match allowed prefix `plans`.
    let sibling_denied = plan_tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "path": "plans_evil/bypass.md",
                    "content": "nope"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("sibling prefix must not bypass plan guard");
    assert!(matches!(sibling_denied, SdkError::CapabilityDenied(_)));

    // Allowed prefix `plans/wave1.md` succeeds.
    plan_tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "path": "plans/wave1.md",
                    "content": "# Plan\n"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("allowed plan prefix must succeed");

    // Allowed dedicated root handle `local` succeeds.
    plan_tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "root_handle": "local",
                    "path": "draft.md",
                    "content": "# Draft\n"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("allowed plan root handle must succeed");

    // ReadOnlyWriteGuard and custom guard block cleanly.
    let ro_tool = WriteFileTool::new()
        .with_write_guard(Arc::new(ReadOnlyWriteGuard::new("session is read-only")));
    let ro_err = ro_tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({ "path": "a.txt", "content": "x" }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("read-only guard must deny writes");
    assert!(matches!(ro_err, SdkError::CapabilityDenied(ref msg) if msg.contains("read-only")));

    let custom_tool = WriteFileTool::new().with_write_guard(Arc::new(RejectExtensionGuard {
        blocked_ext: ".env",
    }));
    let ext_err = custom_tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({ "path": "config/.env", "content": "KEY=1" }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect_err("custom guard must deny .env");
    assert!(matches!(ext_err, SdkError::CapabilityDenied(ref msg) if msg.contains(".env")));
}

#[tokio::test]
async fn write_file_enforces_bounded_byte_cap_and_rejects_traversal_and_uri_misfires() {
    let proxy = Arc::new(RecordingWriteProxy::new(&["workspace"], 5));
    let capped_tool = WriteFileTool::new().with_max_write_bytes(16);

    // Exceeding configured cap fails closed before broker call.
    let cap_err = capped_tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "path": "big.txt",
                    "content": "0123456789abcdefX"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("payload over byte cap must fail");
    assert!(
        matches!(cap_err, SdkError::InvalidArgument(ref msg) if msg.contains("exceeds maximum"))
    );

    // Reject path traversal, absolute paths, URI targets, and read-selector misfires.
    for (bad_path, content) in [
        ("../escape.txt", "x"),
        ("/etc/passwd", "x"),
        ("a\\b.txt", "x"),
        ("local://plan.md", "x"),
        ("http://example.com/a", "x"),
        ("src/a.rs:1-10;src/b.rs:5-9", "x"),
        ("src/a.rs:1-20", ""),
    ] {
        let err = capped_tool
            .execute(
                make_invocation(
                    WRITE_FILE_TOOL_ID,
                    serde_json::json!({ "path": bad_path, "content": content }),
                    5,
                ),
                make_ctx(proxy.clone()),
            )
            .await
            .expect_err("invalid write target must fail");
        assert!(
            matches!(err, SdkError::Contract(_) | SdkError::InvalidArgument(_)),
            "unexpected error for {bad_path:?}: {err:?}"
        );
    }

    // Stale lease epoch propagates cleanly.
    let stale_err = capped_tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({ "path": "ok.txt", "content": "hi" }),
                99,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("stale lease epoch must be rejected");
    assert!(matches!(stale_err, SdkError::StaleEpoch(_)));
    assert_eq!(proxy.write_count(), 0);
}

#[tokio::test]
async fn write_file_reports_shebang_executable_hint_and_ignores_rust_inner_attributes() {
    let proxy = Arc::new(RecordingWriteProxy::new(&["workspace"], 5));
    let tool = WriteFileTool::new();

    let script_out = tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "path": "scripts/deploy.sh",
                    "content": "#!/usr/bin/env bash\nset -euo pipefail\necho ok\n"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("shebang script write must succeed");
    assert_eq!(script_out.details_json["executable_hint"], true);
    assert_eq!(
        script_out.details_json["shebang_interpreter"],
        "/usr/bin/env bash"
    );

    let rust_out = tool
        .execute(
            make_invocation(
                WRITE_FILE_TOOL_ID,
                serde_json::json!({
                    "path": "src/lib.rs",
                    "content": "#![forbid(unsafe_code)]\npub fn ok() {}\n"
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("rust crate attribute file must succeed");
    assert_eq!(rust_out.details_json["executable_hint"], false);
    assert!(rust_out.details_json.get("shebang_interpreter").is_none());
}
