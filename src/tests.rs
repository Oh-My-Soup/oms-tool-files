//! Tests of both tools over an in-memory host.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use base64::Engine as _;
use oms_contracts::{
    ArtifactDigest, AuthorizationBinding, BranchId, CapabilityEpoch, CapabilitySpec, ContentBlock,
    ContentDigest, ContractSlot, FsConstraints, LeaseEpoch, LogicalCallId, ModuleId,
    ModuleManifest, ModuleTransport, PolicyEpoch, PublisherId, RelativeResourcePath,
    ResourceHandleId, SessionId, ToolInvocation, ToolOutput, ToolProgressUpdate, TrustClass,
    TurnId,
};
use oms_sdk::{
    CancelSignal, EpochSnapshot, HostCapProxy, HostFsDirEntry, HostFsListRequest,
    HostFsListResponse, HostFsReadRequest, HostFsReadResponse, ProgressReporter, ProgressSink,
    SdkError, Tool, ToolExecutionContext,
};

use super::{
    granted_read::GrantedReader,
    grep_scan::fetch_full_utf8_via_broker,
    hashline::{format_hashline_ranges, format_hashline_window, format_raw_ranges},
    *,
};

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
    async fn report(&self, update: ToolProgressUpdate, _chunk: Vec<u8>) -> Result<(), SdkError> {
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
        granted_capabilities: vec![CapabilitySpec::FsRead {
            root_handle: ResourceHandleId::new("workspace-root").unwrap(),
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes: Some(u64::from(MAX_READ_BYTES_CAP)),
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        }],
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
    assert!(text_of(&listed).contains("Partial listing: showing 1 entries"));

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
    for descriptor in [
        ReadFileTool.descriptor(),
        ObservableReadFileTool::new().descriptor(),
        ListDirTool.descriptor(),
    ] {
        let footprint = descriptor.conflict_footprint.unwrap();
        assert_eq!(footprint.read_resources[0].as_str(), DEFAULT_ROOT_HANDLE);
        assert_eq!(footprint.write_resources, []);
    }
}

#[tokio::test]
async fn read_file_hashline_mode_windowing_and_observer() {
    let mut proxy = MockHostProxy::new();
    proxy.files.insert(
        "multi.txt".to_owned(),
        b"\xEF\xBB\xBFline1\r\nline2\r\nline3\r\nline4\r\n".to_vec(),
    );
    let proxy = Arc::new(proxy);

    let observed = Arc::new(Mutex::new(Vec::<(String, String, Option<Vec<u32>>)>::new()));
    let obs_clone = Arc::clone(&observed);
    let tool = ObservableReadFileTool::new()
        .with_default_hashline(true)
        .with_observer(Arc::new(move |path, text, lines| {
            obs_clone.lock().unwrap().push((
                path.to_owned(),
                text.to_owned(),
                lines.map(<[u32]>::to_vec),
            ));
        }));

    let expected_tag = compute_hashline_tag("line1\nline2\nline3\nline4\n");
    let ctx = ToolExecutionContext {
        host_caps: proxy,
        progress: ProgressReporter::noop(LogicalCallId::new(1)),
        cancel: CancelSignal::never(),
        earlier_settled: oms_sdk::EarlierSettled::default(),
    };
    let out = tool
        .execute(
            make_invocation(
                "read_file",
                serde_json::json!({
                    "root_handle": "workspace-root",
                    "path": "multi.txt",
                    "offset_line": 2,
                    "limit_lines": 2
                }),
                5,
            ),
            ctx,
        )
        .await
        .expect("hashline windowed read must succeed");

    assert_eq!(out.details_json["format"], "hashline");
    assert_eq!(out.details_json["file_hash"], expected_tag);
    assert_eq!(
        out.content_blocks,
        vec![ContentBlock::Text {
            text: format!("[multi.txt#{expected_tag}]\n…\n2:line2\n3:line3\n…")
        }]
    );

    let snaps = observed.lock().unwrap();
    assert_eq!(snaps.len(), 1);
    assert_eq!(snaps[0].0, "multi.txt");
    assert_eq!(snaps[0].1, "line1\nline2\nline3\nline4\n");
    assert_eq!(snaps[0].2, Some(vec![2, 3]));
}

#[test]
fn hashline_numbering_cannot_amplify_many_empty_lines() {
    let text = "\n".repeat(100_000);
    let window = format_hashline_window("empty.txt", "ABCD", &text, None, None, 64);

    assert!(window.is_cut);
    assert!(
        window.text.len() < 512,
        "bounded input produced {} bytes of output",
        window.text.len()
    );
    assert!(
        window
            .displayed
            .as_ref()
            .is_some_and(|lines| lines.len() < 100),
        "the byte budget must include line-number framing"
    );
}

#[test]
fn marks_for_gaps_between_ranges_count_against_the_limit() {
    let ranges: Vec<LineRange> = (1..1000)
        .step_by(2)
        .map(|line| LineRange {
            start_line: line,
            end_line: Some(line),
        })
        .collect();
    let window = format_hashline_ranges("a.txt", "0000", &"\n".repeat(1000), &ranges, 1000);
    assert!(window.is_cut);
    assert!(window.text.len() < 1000 + 256, "{}", window.text.len());
}

#[test]
fn raw_ranges_keep_an_empty_first_line() {
    let range = LineRange {
        start_line: 1,
        end_line: Some(3),
    };
    let (text, shown, _) = format_raw_ranges("\n\nvalue\n", &[range], 100);
    assert_eq!((text.as_str(), shown), ("\n\nvalue", vec![1, 2, 3]));
}

#[test]
fn an_excluded_directory_can_have_wildcards() {
    let filter = GlobFilterSet::parse(Some("!src/*/generated;!docs/old"), None, None).unwrap();
    for (path, is_shown) in [
        ("src/foo/generated/a/b.rs", false),
        ("docs/old/a.md", false),
        ("src/foo/generated2/a.rs", true),
        ("src/generated/a.rs", true),
    ] {
        assert_eq!(filter.matches(path), is_shown, "{path}");
    }
}

/// Accepts the first update only.
struct FailingProgressSink(Mutex<bool>);

#[async_trait]
impl ProgressSink for FailingProgressSink {
    async fn report(&self, _update: ToolProgressUpdate, _chunk: Vec<u8>) -> Result<(), SdkError> {
        if std::mem::replace(&mut *self.0.lock().unwrap(), true) {
            return Err(SdkError::Internal("lost connection".to_owned()));
        }

        Ok(())
    }
}

#[tokio::test]
async fn read_file_does_not_report_lines_that_the_caller_never_gets() {
    let observed = Arc::new(Mutex::new(0));
    let counter = Arc::clone(&observed);
    let tool = ObservableReadFileTool::new().with_observer(Arc::new(move |_, _, _| {
        *counter.lock().unwrap() += 1;
    }));
    let ctx = ToolExecutionContext {
        host_caps: Arc::new(MockHostProxy::new()),
        progress: ProgressReporter::new(
            LogicalCallId::new(1),
            Arc::new(FailingProgressSink(Mutex::new(false))),
        ),
        cancel: CancelSignal::never(),
        earlier_settled: oms_sdk::EarlierSettled::default(),
    };
    let input = serde_json::json!({ "root_handle": "workspace-root", "path": "hello.txt" });
    let result = tool
        .execute(make_invocation("read_file", input, 5), ctx)
        .await;
    assert!(matches!(result, Err(SdkError::Internal(_))));
    assert_eq!(*observed.lock().unwrap(), 0);
}

#[test]
fn a_glob_list_is_not_split_in_a_negated_class_that_starts_with_a_bracket() {
    let filter = GlobFilterSet::parse(Some("[!];a].rs;*.md"), None, None).unwrap();
    assert_eq!(filter.includes, ["[!];a].rs", "*.md"]);
}

#[tokio::test]
async fn read_file_hashline_streams_files_larger_than_single_chunk_cap() {
    let mut big = String::new();
    for idx in 1..=10_000 {
        writeln!(
            big,
            "line_{idx:05}_padding_padding_padding_padding_padding_padding_padding_end"
        )
        .unwrap();
    }
    assert!(big.len() > MAX_READ_BYTES_CAP as usize);
    assert!(big.len() < MAX_HASHLINE_FILE_BYTES);

    let expected_tag = compute_hashline_tag(&big);
    let mut proxy = MockHostProxy::new();
    proxy.files.insert("big.txt".to_owned(), big.into_bytes());
    let proxy = Arc::new(proxy);

    let tool = ObservableReadFileTool::new().with_default_hashline(true);
    let ctx = ToolExecutionContext {
        host_caps: proxy,
        progress: ProgressReporter::noop(LogicalCallId::new(1)),
        cancel: CancelSignal::never(),
        earlier_settled: oms_sdk::EarlierSettled::default(),
    };
    let out = tool
        .execute(
            make_invocation(
                "read_file",
                serde_json::json!({
                    "root_handle": "workspace-root",
                    "path": "big.txt",
                    "hashline": true,
                    "offset_line": 9999,
                    "limit_lines": 2
                }),
                5,
            ),
            ctx,
        )
        .await
        .expect("chunked 700 KiB hashline windowed read must succeed");

    assert_eq!(out.details_json["format"], "hashline");
    assert_eq!(out.details_json["truncated"], false);
    assert_eq!(out.details_json["file_hash"], expected_tag);
    let ContentBlock::Text { ref text } = out.content_blocks[0] else {
        panic!("expected text");
    };
    assert!(text.starts_with(&format!("[big.txt#{expected_tag}]")));
    assert!(text.contains("9999:line_09999_"));
    assert!(text.contains("10000:line_10000_"));
}

#[tokio::test]
async fn a_further_read_of_grep_needs_a_grant_for_the_file() {
    let ctx = ToolExecutionContext {
        host_caps: Arc::new(MockHostProxy::new()),
        progress: ProgressReporter::noop(LogicalCallId::new(1)),
        cancel: CancelSignal::never(),
        earlier_settled: oms_sdk::EarlierSettled::default(),
    };
    let invocation = make_invocation("grep", serde_json::json!({}), 5);
    let root_handle = ResourceHandleId::new("workspace-root").unwrap();
    let path = RelativeResourcePath::parse("hello.txt").unwrap();
    let mut reader = GrantedReader {
        ctx: &ctx,
        root_handle: &root_handle,
        granted_capabilities: &invocation.granted_capabilities,
        epochs: EpochSnapshot::from_invocation(&invocation),
    };
    let (text, _) = fetch_full_utf8_via_broker(&reader, &path, 100)
        .await
        .unwrap();
    assert_eq!(text.as_deref(), Some("Hello, OMS v2!\n"));

    let other_file = [CapabilitySpec::FsRead {
        root_handle: root_handle.clone(),
        subpath: Some(RelativeResourcePath::parse("src").unwrap()),
        constraints: FsConstraints::default(),
    }];
    reader.granted_capabilities = &other_file;
    let denied = fetch_full_utf8_via_broker(&reader, &path, 100).await;
    assert!(matches!(denied, Err(SdkError::CapabilityDenied(_))));
}

/// Read `content` as `a.txt` with the extra `arguments`. Returns the output and what the observer
/// was told.
async fn read_content(
    default_hashline: bool,
    content: &[u8],
    arguments: serde_json::Value,
) -> (ToolOutput, Vec<Option<Vec<u32>>>) {
    let mut proxy = MockHostProxy::new();
    proxy.files.insert("a.txt".to_owned(), content.to_vec());
    let observed = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&observed);
    let tool = ObservableReadFileTool::new()
        .with_default_hashline(default_hashline)
        .with_observer(Arc::new(move |_, _, lines| {
            sink.lock().unwrap().push(lines.map(<[u32]>::to_vec));
        }));
    let mut input = serde_json::json!({ "root_handle": "workspace-root", "path": "a.txt" });
    for (name, value) in arguments.as_object().unwrap() {
        input[name] = value.clone();
    }
    let ctx = ToolExecutionContext {
        host_caps: Arc::new(proxy),
        progress: ProgressReporter::noop(LogicalCallId::new(1)),
        cancel: CancelSignal::never(),
        earlier_settled: oms_sdk::EarlierSettled::default(),
    };
    let output = tool
        .execute(make_invocation("read_file", input, 5), ctx)
        .await
        .unwrap();
    let observed = observed.lock().unwrap().clone();
    (output, observed)
}

fn text_of(output: &ToolOutput) -> &str {
    match &output.content_blocks[0] {
        ContentBlock::Text { text } => text,
        other => panic!("expected text, got {other:?}"),
    }
}

#[tokio::test]
async fn a_file_that_is_too_large_for_hashline_starts_with_its_first_bytes() {
    let content = b"0123456789abcde\n".repeat(MAX_HASHLINE_FILE_BYTES / 16 + 1);
    let (output, observed) = read_content(true, &content, serde_json::json!({})).await;
    assert_eq!(output.details_json["format"], "raw");
    assert_eq!(output.details_json["truncated"], true);
    assert_eq!(text_of(&output).len(), DEFAULT_MAX_READ_BYTES as usize);
    assert!(text_of(&output).starts_with("0123456789abcde\n"));
    assert_eq!(observed.len(), 0);
}

#[tokio::test]
async fn max_bytes_limits_hashline_and_base64_output() {
    let (output, observed) = read_content(
        true,
        b"aaaa\nbbbb\ncccc\n",
        serde_json::json!({ "max_bytes": 14 }),
    )
    .await;
    let tag = compute_hashline_tag("aaaa\nbbbb\ncccc\n");
    assert_eq!(
        text_of(&output),
        format!(
            "[a.txt#{tag}]\n1:aaaa\n2:bbbb\n… (output limit reached; continue with `offset_line: 3`)"
        )
    );
    assert_eq!(output.details_json["truncated"], true);
    assert_eq!(observed, [Some(vec![1, 2])]);

    let empty_lines = "\n".repeat(200_000);
    let (output, _) = read_content(true, empty_lines.as_bytes(), serde_json::json!({})).await;
    assert!(text_of(&output).len() < DEFAULT_MAX_READ_BYTES as usize + 200);
    assert_eq!(output.details_json["truncated"], true);

    let long_line = "x".repeat(MAX_READ_BYTES_CAP as usize);
    let (output, observed) = read_content(true, long_line.as_bytes(), serde_json::json!({})).await;
    assert!(text_of(&output).contains("line 1 needs 524291 bytes with its number"));
    assert_eq!(observed, [Some(Vec::new())]);

    // The line itself is within the limit, but not with its number.
    let (output, _) = read_content(true, b"abc\n", serde_json::json!({ "max_bytes": 4 })).await;
    assert!(text_of(&output).contains("line 1 needs 6 bytes with its number"));
    let almost = "x".repeat(DEFAULT_MAX_READ_BYTES as usize - 2);
    let (output, _) = read_content(true, almost.as_bytes(), serde_json::json!({})).await;
    assert!(text_of(&output).contains("line 1 needs 262145 bytes with its number"));

    let (output, _) = read_content(true, &[0xff; 100], serde_json::json!({ "max_bytes": 3 })).await;
    assert_eq!(text_of(&output), "////");
    assert_eq!(output.details_json["bytes_read"], 3);
    assert_eq!(output.details_json["truncated"], true);
}

#[tokio::test]
async fn only_the_header_and_a_short_note_exceed_max_bytes() {
    let empty = "\n".repeat(300_000);
    let short = "a\n€\n".repeat(100_000);
    let long = format!("a\n{}\nb\n", "x".repeat(1024 * 1024));
    for content in [&empty, &short, &long] {
        for max_bytes in [1, 1000, MAX_READ_BYTES_CAP] {
            for arguments in [
                serde_json::json!({ "max_bytes": max_bytes }),
                serde_json::json!({ "max_bytes": max_bytes, "offset_line": 2, "limit_lines": 1 }),
                serde_json::json!({ "max_bytes": max_bytes, "offset_line": 2 }),
            ] {
                let (output, _) = read_content(true, content.as_bytes(), arguments.clone()).await;
                let text = text_of(&output);
                let header = text.lines().next().unwrap().len();
                assert!(
                    text.len() <= header + max_bytes as usize + 256,
                    "{arguments}: {}",
                    text.len()
                );
            }
        }
    }
}

#[tokio::test]
async fn a_chunk_ends_between_two_characters() {
    let content = "aäb".as_bytes();
    let mut text = String::new();
    while text.len() < content.len() {
        let (output, _) = read_content(
            false,
            content,
            serde_json::json!({ "max_bytes": 2, "offset": text.len() }),
        )
        .await;
        assert_eq!(output.details_json["encoding"], "utf-8");
        assert_eq!(output.details_json["bytes_read"], text_of(&output).len());
        text.push_str(text_of(&output));
    }
    assert_eq!(text, "aäb");
}

/// Contents and the tag and lines they are read as. The tests of `oms-tool-files` and
/// `oms-tool-edit` have the same table, because `read_file` gives out the tags that `edit` checks
/// and the two crates cannot share code.
const TAGGED_CONTENTS: [(&str, &str, &[&str]); 12] = [
    ("", "5D05", &[]),
    ("a", "7456", &["a"]),
    ("a\n", "9585", &["a"]),
    ("a\n\n", "4F66", &["a", ""]),
    ("a\r\nb\r\n", "9A46", &["a", "b"]),
    ("\u{FEFF}a\r\nb", "6540", &["a", "b"]),
    ("\u{FEFF}\u{FEFF}a\n", "6132", &["\u{FEFF}a"]),
    ("a \t\r\nb  \n", "9A46", &["a \t", "b  "]),
    ("a\rb\r\r\nc", "214A", &["a", "b", "", "c"]),
    ("\r\n", "D352", &[""]),
    ("ä€𝄞\u{2028}x\n", "8888", &["ä€𝄞\u{2028}x"]),
    (
        "0123456789abcdef  \n0123456789abcdef\t0123456789abcdef\n",
        "4623",
        &["0123456789abcdef  ", "0123456789abcdef\t0123456789abcdef"],
    ),
];

#[tokio::test]
async fn tags_and_lines_are_those_of_the_edit_tool() {
    for (content, tag, lines) in TAGGED_CONTENTS {
        let (output, _) = read_content(true, content.as_bytes(), serde_json::json!({})).await;
        let mut expected = format!("[a.txt#{tag}]");
        for (index, line) in lines.iter().enumerate() {
            write!(expected, "\n{}:{line}", index + 1).unwrap();
        }
        assert_eq!(text_of(&output), expected, "{content:?}");
        assert_eq!(output.details_json["file_hash"], tag);
    }
}

#[tokio::test]
async fn read_file_and_list_dir_fail_closed_on_empty_grants_and_list_dir_defaults_workspace() {
    let mut proxy = MockHostProxy::new();
    proxy.allowed_root = ResourceHandleId::new("workspace").unwrap();
    let proxy = Arc::new(proxy);

    let make_ctx = || ToolExecutionContext {
        host_caps: proxy.clone(),
        progress: ProgressReporter::noop(LogicalCallId::new(1)),
        cancel: CancelSignal::never(),
        earlier_settled: oms_sdk::EarlierSettled::default(),
    };

    // Empty `granted_capabilities` MUST fail closed on `read_file` and `list_dir` (`CS-34`).
    let mut empty_read =
        make_invocation("read_file", serde_json::json!({ "path": "hello.txt" }), 5);
    empty_read.granted_capabilities.clear();
    assert!(matches!(
        ReadFileTool.execute(empty_read.clone(), make_ctx()).await,
        Err(SdkError::CapabilityDenied(_))
    ));
    assert!(matches!(
        ObservableReadFileTool::new()
            .execute(empty_read, make_ctx())
            .await,
        Err(SdkError::CapabilityDenied(_))
    ));

    let mut empty_list = make_invocation("list_dir", serde_json::json!({}), 5);
    empty_list.granted_capabilities.clear();
    assert!(matches!(
        ListDirTool.execute(empty_list, make_ctx()).await,
        Err(SdkError::CapabilityDenied(_))
    ));

    // Omitting `root_handle` on `list_dir` defaults to `"workspace"`.
    let mut implicit_list = make_invocation("list_dir", serde_json::json!({}), 5);
    implicit_list.granted_capabilities = ListDirTool
        .invocation_capabilities(&serde_json::json!({}))
        .unwrap();
    let out = ListDirTool
        .execute(implicit_list, make_ctx())
        .await
        .expect("list_dir with omitted root_handle must default to workspace");
    assert_eq!(out.details_json["entry_count"], 2);
}
