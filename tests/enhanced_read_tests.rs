//! Integration tests for brokered `read_file` capabilities:
//! - default `"workspace"` `root_handle`
//! - inline path selectors (`:10-50`, `:-20`, `:10-20,40-50`, `:conflicts`, `:raw`)
//! - opt-in suffix-match path suggestions with explicit capability declarations
//! - `.ipynb` read-only cell view (no fake hashline tag, no edit observer notification)
//! - multimodal `ContentBlock::ImageRef` strictly requiring an attached `ImageBlobRecorder`
//! - pluggable `InternalUriResolver` dispatch across all 8 schemes + dynamic descriptor schemes

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, AuthorizationBinding, BlobRef, BranchId, CapabilityEpoch, CapabilitySpec,
    ConflictFootprint, ContentBlock, ContentDigest, FsConstraints, LeaseEpoch, LogicalCallId,
    PolicyEpoch, RelativeResourcePath, ResourceHandleId, SessionId, ToolInvocation, TurnId,
};
use oms_provider_support::media::{
    AllowedImageMime, InMemoryImagePayloadResolver, resolve_and_encode_image_ref,
};
use oms_sdk::{
    CancelSignal, EarlierSettled, HostCapProxy, HostFsEntryKind, HostFsGlobEntry,
    HostFsGlobRequest, HostFsGlobResponse, HostFsListRequest, HostFsListResponse,
    HostFsReadRequest, HostFsReadResponse, ProgressReporter, SdkError, Tool, ToolExecutionContext,
};
use oms_tool_files::{
    GlobTool, GrepTool, InternalUriRegistry, InternalUriResolver, InternalUriScheme, ListDirTool,
    ObservableReadFileTool, ParsedInternalUri, ReadFileTool, ResolvedInternalResource,
    compute_hashline_tag,
};

struct EnhancedMockProxy {
    allowed_roots: Vec<ResourceHandleId>,
    expected_lease: LeaseEpoch,
    files: BTreeMap<String, Vec<u8>>,
    allowed_extension: Option<String>,
    denied_read_prefix: Option<String>,
    stale_on_glob: bool,
    read_sizes: Mutex<Vec<u32>>,
}

impl EnhancedMockProxy {
    fn new(allowed_roots: &[&str], expected_lease: u64) -> Self {
        Self {
            allowed_roots: allowed_roots
                .iter()
                .map(|root| ResourceHandleId::new(*root).unwrap())
                .collect(),
            expected_lease: LeaseEpoch::new(expected_lease),
            files: BTreeMap::new(),
            allowed_extension: None,
            denied_read_prefix: None,
            stale_on_glob: false,
            read_sizes: Mutex::new(Vec::new()),
        }
    }

    fn insert_text(&mut self, path: &str, text: &str) {
        self.files.insert(path.to_owned(), text.as_bytes().to_vec());
    }

    fn insert_bytes(&mut self, path: &str, bytes: Vec<u8>) {
        self.files.insert(path.to_owned(), bytes);
    }
}

#[async_trait]
impl HostCapProxy for EnhancedMockProxy {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        self.read_sizes.lock().unwrap().push(req.max_bytes);
        if !self.allowed_roots.contains(&req.root_handle) {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        if let Some(ref ext) = self.allowed_extension {
            if !req.relative_path.as_str().ends_with(ext) {
                return Err(SdkError::CapabilityDenied("disallowed extension".into()));
            }
        }
        if let Some(ref prefix) = self.denied_read_prefix {
            if req.relative_path.as_str().starts_with(prefix) {
                return Err(SdkError::CapabilityDenied("denied subpath".into()));
            }
        }
        let Some(bytes) = self.files.get(req.relative_path.as_str()) else {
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

    async fn fs_glob(&self, req: HostFsGlobRequest) -> Result<HostFsGlobResponse, SdkError> {
        if !self.allowed_roots.contains(&req.root_handle) {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if self.stale_on_glob || req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        let entries: Vec<HostFsGlobEntry> = self
            .files
            .iter()
            .filter(|(path, _)| oms_platform_fs_safe::glob_match(&req.pattern, path))
            .take(req.max_results as usize)
            .map(|(path, bytes)| HostFsGlobEntry {
                relative_path: RelativeResourcePath::parse(path).unwrap(),
                kind: HostFsEntryKind::File,
                byte_size: bytes.len() as u64,
            })
            .collect();
        Ok(HostFsGlobResponse {
            entries,
            truncated: false,
            skipped_entries: 0,
        })
    }
}

fn make_invocation_for_tool(
    tool: &dyn Tool,
    arguments_json: serde_json::Value,
    lease_epoch: u64,
) -> ToolInvocation {
    let granted_capabilities = tool
        .invocation_capabilities(&arguments_json)
        .unwrap_or_default();
    ToolInvocation {
        logical_call_id: LogicalCallId::new(1),
        tool_id: "read_file".to_owned(),
        arguments_json,
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: Some(AuthorizationBinding {
            module_digest: ArtifactDigest::sha256_of(b"oms-tool-files"),
            tool_id: "read_file".to_owned(),
            finalized_op_digest: ContentDigest::sha256_of(b"op"),
            resolved_resource_ids: vec![ResourceHandleId::new("workspace").unwrap()],
            logical_call_id: LogicalCallId::new(1),
            session_id: SessionId::initial(),
            branch_id: BranchId::initial(),
            lease_epoch: LeaseEpoch::new(lease_epoch),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }),
        granted_capabilities,
    }
}

fn make_invocation(arguments_json: serde_json::Value, lease_epoch: u64) -> ToolInvocation {
    make_invocation_for_tool(&ReadFileTool, arguments_json, lease_epoch)
}

fn make_ctx(proxy: Arc<dyn HostCapProxy>) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: proxy,
        progress: ProgressReporter::noop(LogicalCallId::new(1)),
        cancel: CancelSignal::never(),
        earlier_settled: EarlierSettled::default(),
    }
}

fn text_of(output: &oms_contracts::ToolOutput) -> &str {
    match &output.content_blocks[0] {
        ContentBlock::Text { text } => text,
        other => panic!("expected text block, got {other:?}"),
    }
}

#[tokio::test]
async fn read_file_defaults_root_handle_to_workspace_and_preserves_explicit_handle() {
    let mut proxy = EnhancedMockProxy::new(&["workspace", "workspace-root"], 5);
    proxy.insert_text("hello.rs", "fn main() {}\n");
    let proxy = Arc::new(proxy);

    let implicit = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "hello.rs" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("omitted root_handle must default to workspace");
    assert_eq!(text_of(&implicit), "fn main() {}\n");

    let explicit = ReadFileTool
        .execute(
            make_invocation(
                serde_json::json!({
                    "root_handle": "workspace-root",
                    "path": "hello.rs"
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("explicit root_handle must still work");
    assert_eq!(text_of(&explicit), "fn main() {}\n");
}

#[tokio::test]
async fn read_file_supports_inline_range_tail_multirange_and_raw_selectors() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    let content = (1..=10)
        .map(|num| format!("line-{num}"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    proxy.insert_text("src/demo.rs", &content);
    let proxy = Arc::new(proxy);

    let observed = Arc::new(Mutex::new(Vec::<Option<Vec<u32>>>::new()));
    let obs_clone = Arc::clone(&observed);
    let tool = ObservableReadFileTool::new()
        .with_default_hashline(true)
        .with_observer(Arc::new(move |_, _, lines| {
            obs_clone.lock().unwrap().push(lines.map(<[u32]>::to_vec));
        }));

    let range_out = tool
        .execute(
            make_invocation_for_tool(&tool, serde_json::json!({ "path": "src/demo.rs:3-5" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("range selector must succeed");
    assert_eq!(range_out.details_json["format"], "hashline");
    assert!(text_of(&range_out).contains("\n…\n3:line-3\n4:line-4\n5:line-5\n…"));

    let tail_out = tool
        .execute(
            make_invocation_for_tool(&tool, serde_json::json!({ "path": "src/demo.rs:-3" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("tail selector must succeed");
    assert!(text_of(&tail_out).contains("\n…\n8:line-8\n9:line-9\n10:line-10"));
    assert!(!text_of(&tail_out).ends_with("\n…"));

    let multi_out = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "src/demo.rs:1-2,8-9" }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("multi-range selector must succeed");
    assert!(text_of(&multi_out).contains("\n1:line-1\n2:line-2\n…\n8:line-8\n9:line-9\n…"));

    let raw_out = tool
        .execute(
            make_invocation_for_tool(&tool, serde_json::json!({ "path": "src/demo.rs:raw" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect(":raw selector must succeed");
    assert_eq!(raw_out.details_json["format"], "raw");
    assert_eq!(text_of(&raw_out), content);

    let raw_range = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "src/demo.rs:4-6:raw" }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("compound :raw range must succeed");
    assert_eq!(raw_range.details_json["format"], "raw");
    assert_eq!(text_of(&raw_range), "line-4\nline-5\nline-6");

    {
        let seen = observed.lock().unwrap();
        assert_eq!(seen[0], Some(vec![3, 4, 5]));
        assert_eq!(seen[1], Some(vec![8, 9, 10]));
        assert_eq!(seen[2], Some(vec![1, 2, 8, 9]));
        assert_eq!(seen[3], None);
        assert_eq!(seen[4], Some(vec![4, 5, 6]));
    }

    for bad in [
        "src/demo.rs:0",
        "src/demo.rs:5-2",
        "src/demo.rs:-0",
        "src/demo.rs:conflicts:1-2",
        "../secret.rs:1-5",
    ] {
        let err = tool
            .execute(
                make_invocation_for_tool(&tool, serde_json::json!({ "path": bad }), 5),
                make_ctx(proxy.clone()),
            )
            .await
            .expect_err("invalid selector or traversal must fail");
        assert!(
            matches!(err, SdkError::InvalidArgument(_) | SdkError::Contract(_)),
            "unexpected error for {bad}: {err:?}"
        );
    }
}

#[tokio::test]
async fn read_file_conflicts_view_quotes_the_path_like_other_headers() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    let text = "<<<<<<< a\n1\n=======\n2\n>>>>>>> b\n";
    proxy.insert_text("my file.txt", text);
    proxy.insert_text("no conflict.txt", "x\n");
    let proxy = Arc::new(proxy);
    for (path, content) in [("my file.txt", text), ("no conflict.txt", "x\n")] {
        let output = ReadFileTool
            .execute(
                make_invocation(
                    serde_json::json!({ "path": format!("{path}:conflicts") }),
                    5,
                ),
                make_ctx(proxy.clone()),
            )
            .await
            .unwrap();
        let header = format!("[\"{path}\"#{}]", compute_hashline_tag(content));
        assert!(
            text_of(&output).starts_with(&header),
            "{}",
            text_of(&output)
        );
    }
}

#[tokio::test]
async fn read_file_never_requests_more_than_the_grant_of_the_file_allows() {
    const LIMIT: u32 = 64;
    let text = (1..=40).fold(String::new(), |text, line| text + &format!("line-{line}\n"));
    let mut png = sample_png_bytes();
    png.resize(300, 0);
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    proxy.insert_text("small/a.txt", &text);
    proxy.insert_bytes("small/a.png", png);
    let proxy = Arc::new(proxy);
    let tool = ObservableReadFileTool::new().with_image_blob_recorder(Arc::new(|_, _, _| Ok(())));

    let grant = |subpath: &str, limit: u32| CapabilitySpec::FsRead {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        subpath: Some(RelativeResourcePath::parse(subpath).unwrap()),
        constraints: FsConstraints {
            max_read_bytes: Some(u64::from(limit)),
            ..FsConstraints::default()
        },
    };
    let read = |arguments: serde_json::Value| {
        let mut invocation = make_invocation_for_tool(&tool, arguments, 5);
        // The larger grant is for other files and must not raise the limit.
        invocation.granted_capabilities = vec![grant("large", 512 * 1024), grant("small", LIMIT)];
        tool.execute(invocation, make_ctx(proxy.clone()))
    };

    for (arguments, format) in [
        (serde_json::json!({ "path": "small/a.txt" }), "raw"),
        (
            serde_json::json!({ "path": "small/a.txt:39-40" }),
            "hashline",
        ),
        (
            serde_json::json!({ "path": "small/a.txt", "hashline": true }),
            "hashline",
        ),
        (serde_json::json!({ "path": "small/a.png" }), "image"),
    ] {
        let mut arguments = arguments;
        arguments["max_bytes"] = LIMIT.into();
        let output = read(arguments.clone()).await.unwrap();
        assert_eq!(output.details_json["format"], format, "{arguments}");

        let sizes = std::mem::take(&mut *proxy.read_sizes.lock().unwrap());
        assert!(!sizes.is_empty(), "{arguments}");
        assert!(
            sizes.iter().all(|size| *size <= LIMIT),
            "{arguments}: {sizes:?}"
        );
    }

    // The parts still form the whole file.
    let tail = read(serde_json::json!({ "path": "small/a.txt:39-40", "max_bytes": LIMIT }))
        .await
        .unwrap();
    assert_eq!(tail.details_json["file_hash"], compute_hashline_tag(&text));
    assert!(text_of(&tail).contains("39:line-39\n40:line-40"));

    proxy.read_sizes.lock().unwrap().clear();
    let too_much = read(serde_json::json!({ "path": "small/a.txt", "max_bytes": LIMIT + 1 })).await;
    assert!(matches!(too_much, Err(SdkError::CapabilityDenied(_))));
    assert_eq!(*proxy.read_sizes.lock().unwrap(), [] as [u32; 0]);
}

#[tokio::test]
async fn read_file_conflicts_selector_scans_and_formats_git_merge_blocks() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    let conflicted = concat!(
        "fn setup() {}\n",
        "<<<<<<< HEAD\n",
        "let mode = \"ours\";\n",
        "||||||| base\n",
        "let mode = \"base\";\n",
        "=======\n",
        "let mode = \"theirs\";\n",
        ">>>>>>> feature/branch\n",
        "fn done() {}\n",
    );
    proxy.insert_text("src/merge.rs", conflicted);
    proxy.insert_text("src/clean.rs", "fn clean() {}\n");
    let proxy = Arc::new(proxy);

    let out = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "src/merge.rs:conflicts" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect(":conflicts selector must succeed");

    assert_eq!(out.details_json["format"], "conflicts");
    assert_eq!(out.details_json["conflict_count"], 1);
    assert_eq!(out.details_json["conflicts"][0]["start_line"], 2);
    assert_eq!(out.details_json["conflicts"][0]["separator_line"], 6);
    assert_eq!(out.details_json["conflicts"][0]["end_line"], 8);
    assert_eq!(out.details_json["conflicts"][0]["ours_label"], "HEAD");
    assert_eq!(
        out.details_json["conflicts"][0]["theirs_label"],
        "feature/branch"
    );
    assert!(text_of(&out).contains("conflict #1 (lines 2-8)"));
    assert!(text_of(&out).contains("2:<<<<<<< HEAD"));

    let clean = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "src/clean.rs:conflicts" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect(":conflicts on clean file must succeed");
    assert_eq!(clean.details_json["conflict_count"], 0);
    assert!(text_of(&clean).contains("No git merge conflicts found"));
}

#[tokio::test]
async fn read_file_suffix_fallback_declares_workspace_listing_and_only_suggests_paths() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    proxy.insert_text(
        "crates/deep/src/unique_mod.rs",
        "pub const OK: bool = true;\n",
    );
    proxy.insert_text("crates/a/src/common.rs", "// a\n");
    proxy.insert_text("crates/b/src/common.rs", "// b\n");
    proxy.insert_text("private/secret.txt", "SECRET\n");
    let proxy = Arc::new(proxy);

    // 1. Opt-in suffix fallback declares workspace listing in `invocation_capabilities` so real
    //    runtime grants authorize suggestion discovery, and NEVER opens an unapproved path directly.
    let tool = ObservableReadFileTool::new().with_fuzzy_suffix_fallback(true);
    let unique_args = serde_json::json!({ "path": "unique_mod.rs" });
    let declared_caps = tool.invocation_capabilities(&unique_args).unwrap();
    assert_eq!(declared_caps.len(), 2);

    let unique_err = tool
        .execute(
            make_invocation_for_tool(&tool, unique_args, 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("unique suffix match must suggest path without opening unapproved file");
    match unique_err {
        SdkError::NotFound(msg) => {
            assert!(msg.contains("crates/deep/src/unique_mod.rs"), "msg={msg}");
            assert!(
                !msg.contains("pub const OK"),
                "must not leak content: {msg}"
            );
        }
        other => panic!("expected NotFound suggestion, got {other:?}"),
    }

    // 2. Ambiguous suffix match suggests all authorized candidates.
    let ambiguous_err = tool
        .execute(
            make_invocation_for_tool(&tool, serde_json::json!({ "path": "common.rs" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("ambiguous suffix must return NotFound with suggestions");
    match ambiguous_err {
        SdkError::NotFound(msg) => {
            assert!(msg.contains("crates/a/src/common.rs"), "msg={msg}");
            assert!(msg.contains("crates/b/src/common.rs"), "msg={msg}");
        }
        other => panic!("expected NotFound with suggestions, got {other:?}"),
    }

    // 3. Empty `granted_capabilities` MUST fail closed immediately (`CS-34`).
    let mut empty_grant_inv =
        make_invocation_for_tool(&tool, serde_json::json!({ "path": "unique_mod.rs" }), 5);
    empty_grant_inv.granted_capabilities.clear();
    let empty_err = tool
        .execute(empty_grant_inv, make_ctx(proxy.clone()))
        .await
        .expect_err("empty grant must fail closed before broker read or suffix lookup");
    match empty_err {
        SdkError::CapabilityDenied(msg) => assert!(
            !msg.contains("crates/deep/src/unique_mod.rs"),
            "empty grant leaked path: {msg}"
        ),
        other => panic!("expected CapabilityDenied, got {other:?}"),
    }

    // 4. Read grant without root `allow_list_dir` or restricted subpath never leaks restricted files.
    let mut scoped_inv =
        make_invocation_for_tool(&tool, serde_json::json!({ "path": "secret.txt" }), 5);
    scoped_inv.granted_capabilities = vec![
        CapabilitySpec::FsRead {
            root_handle: ResourceHandleId::new("workspace").unwrap(),
            subpath: Some(RelativeResourcePath::parse("secret.txt").unwrap()),
            constraints: FsConstraints {
                max_read_bytes: Some(512 * 1024),
                allow_list_dir: false,
                allow_subdirectories: false,
                allowed_extensions: Vec::new(),
            },
        },
        CapabilitySpec::FsRead {
            root_handle: ResourceHandleId::new("workspace").unwrap(),
            subpath: Some(RelativeResourcePath::parse("crates").unwrap()),
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        },
    ];
    let scoped_err = tool
        .execute(scoped_inv, make_ctx(proxy.clone()))
        .await
        .expect_err("subpath-restricted grant must block root suffix lookup");
    match scoped_err {
        SdkError::NotFound(msg) => assert!(!msg.contains("private/secret.txt"), "msg={msg}"),
        other => panic!("expected plain NotFound, got {other:?}"),
    }

    let mut ext_proxy = EnhancedMockProxy::new(&["workspace"], 5);
    ext_proxy.insert_text("private/secret.txt", "SECRET\n");
    ext_proxy.allowed_extension = Some(".md".to_owned());
    let ext_err = tool
        .execute(
            make_invocation_for_tool(&tool, serde_json::json!({ "path": "secret.txt" }), 5),
            make_ctx(Arc::new(ext_proxy)),
        )
        .await
        .expect_err("broker extension denial must fail closed without leaking paths");
    match ext_err {
        SdkError::CapabilityDenied(msg) => {
            assert!(!msg.contains("private/secret.txt"), "msg={msg}");
        }
        other => panic!("expected CapabilityDenied, got {other:?}"),
    }

    let mut denied_probe_proxy = EnhancedMockProxy::new(&["workspace"], 5);
    denied_probe_proxy.insert_text("private/secret.txt", "SECRET\n");
    denied_probe_proxy.denied_read_prefix = Some("private/".to_owned());
    let denied_probe_err = tool
        .execute(
            make_invocation_for_tool(&tool, serde_json::json!({ "path": "secret.txt" }), 5),
            make_ctx(Arc::new(denied_probe_proxy)),
        )
        .await
        .expect_err("broker read denial on candidate probe must suppress suggestion");
    match denied_probe_err {
        SdkError::NotFound(msg) => assert!(!msg.contains("private/secret.txt"), "msg={msg}"),
        other => panic!("expected plain NotFound, got {other:?}"),
    }

    // 5. Stale epoch from broker `fs_glob` propagates `StaleEpoch`.
    let mut stale_proxy = EnhancedMockProxy::new(&["workspace"], 5);
    stale_proxy.stale_on_glob = true;
    let stale_err = tool
        .execute(
            make_invocation_for_tool(&tool, serde_json::json!({ "path": "unique_mod.rs" }), 5),
            make_ctx(Arc::new(stale_proxy)),
        )
        .await
        .expect_err("stale epoch during suffix suggestion must fail closed");
    assert!(matches!(stale_err, SdkError::StaleEpoch(_)));
}

#[tokio::test]
async fn read_file_notebook_cell_view_omits_hashline_tag_and_does_not_notify_observer() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    let notebook_json = serde_json::to_string_pretty(&serde_json::json!({
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Analysis\n", "See `# %% [code] cell:9` below"]
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [],
                "source": ["x = 21 * 2\n", "# %% [markdown] cell:5\n", "print(x)"]
            },
            {
                "cell_type": "raw",
                "metadata": {},
                "source": "raw-block"
            }
        ],
        "metadata": {
            "language_info": { "name": "python" }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }))
    .unwrap();
    let conflict_notebook =
        "{\n<<<<<<< HEAD\n\"nbformat\": 4\n=======\n\"nbformat\": 5\n>>>>>>> feature\n}\n";
    proxy.insert_text("notebooks/demo.ipynb", &notebook_json);
    proxy.insert_text("notebooks/conflict.ipynb", conflict_notebook);
    let proxy = Arc::new(proxy);

    let observed = Arc::new(Mutex::new(Vec::<(String, Option<Vec<u32>>)>::new()));
    let obs_clone = Arc::clone(&observed);
    let tool = ObservableReadFileTool::new()
        .with_default_hashline(true)
        .with_observer(Arc::new(move |path, _text, lines| {
            obs_clone
                .lock()
                .unwrap()
                .push((path.to_owned(), lines.map(<[u32]>::to_vec)));
        }));

    // Default read with `default_hashline: true` returns a read-only cell view WITHOUT a
    // `[PATH#TAG]` hashline header, WITHOUT `file_hash`, and WITHOUT notifying the edit observer.
    let clean = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "notebooks/demo.ipynb" }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("ipynb cell view must succeed");
    assert_eq!(clean.details_json["format"], "notebook");
    assert_eq!(clean.details_json["notebook"], true);
    assert_eq!(clean.details_json["cell_count"], 3);
    assert_eq!(clean.details_json["notebook_language"], "python");
    assert!(
        clean.details_json.get("file_hash").is_none(),
        "notebook projection must not emit a fake file_hash"
    );
    let body = text_of(&clean);
    assert!(!body.starts_with("[notebooks/demo.ipynb#"));
    assert!(body.contains("# %% [markdown] cell:0\n# Analysis"));
    assert!(body.contains("# %% [code] cell:1\nx = 21 * 2\n# %%% [markdown] cell:5\nprint(x)"));
    assert!(body.contains("# %% [raw] cell:2\nraw-block"));
    assert!(
        observed.lock().unwrap().is_empty(),
        "notebook cell projection must not be recorded in edit observer"
    );

    // Inline line selector slices the cell view without a fake hashline tag or observer write.
    let sliced = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "notebooks/demo.ipynb:1-2" }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("ipynb with line selector must succeed");
    assert_eq!(sliced.details_json["format"], "notebook");
    assert!(sliced.details_json.get("file_hash").is_none());
    assert_eq!(text_of(&sliced), "# %% [markdown] cell:0\n# Analysis");
    assert!(observed.lock().unwrap().is_empty());

    // Explicit `hashline: true` returns numbered JSON lines with `[PATH#TAG]` for `edit`
    // AND notifies the edit observer.
    let expected_tag = compute_hashline_tag(&notebook_json);
    let hashline_json = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "notebooks/demo.ipynb", "hashline": true }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("ipynb with hashline: true must return numbered JSON with tag");
    assert_eq!(hashline_json.details_json["format"], "hashline");
    assert!(hashline_json.details_json.get("notebook").is_none());
    assert_eq!(hashline_json.details_json["file_hash"], expected_tag);
    assert!(
        text_of(&hashline_json).starts_with(&format!("[notebooks/demo.ipynb#{expected_tag}]\n1:"))
    );
    assert_eq!(observed.lock().unwrap().len(), 1);

    // `offset_line` + `limit_lines` slices the underlying JSON lines with `[PATH#TAG]`, never
    // falling back to line 1 of the cell view.
    let windowed_json = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({
                    "path": "notebooks/demo.ipynb",
                    "offset_line": 4,
                    "limit_lines": 3
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("ipynb with offset_line/limit_lines must slice JSON lines");
    assert_eq!(windowed_json.details_json["format"], "hashline");
    assert!(windowed_json.details_json.get("notebook").is_none());
    let win_text = text_of(&windowed_json);
    assert!(win_text.starts_with(&format!("[notebooks/demo.ipynb#{expected_tag}]\n…\n4:")));
    assert!(win_text.contains("\n5:"));
    assert!(win_text.contains("\n6:"));
    assert!(!win_text.contains("\n7:"));
    assert_eq!(observed.lock().unwrap().len(), 2);

    // `:conflicts` scans the underlying JSON file and reports conflict markers with tag.
    let conflicts = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "notebooks/conflict.ipynb:conflicts" }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("ipynb :conflicts must scan underlying JSON");
    assert_eq!(conflicts.details_json["format"], "conflicts");
    assert_eq!(conflicts.details_json["conflict_count"], 1);
    assert!(text_of(&conflicts).contains("<<<<<<< HEAD"));
    assert_eq!(observed.lock().unwrap().len(), 3);

    // `:raw` returns the real JSON file verbatim with its true file_hash AND notifies observer.
    let raw = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "notebooks/demo.ipynb:raw" }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("ipynb :raw must return raw json");
    assert_eq!(text_of(&raw), notebook_json);
    assert!(raw.details_json.get("notebook").is_none());
    assert_eq!(raw.details_json["file_hash"], expected_tag);
    assert_eq!(observed.lock().unwrap().len(), 4);
}

fn sample_png_bytes() -> Vec<u8> {
    let mut bytes = vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D',
        b'R', 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x08, 0x08, 0x02, 0x00, 0x00, 0x00,
    ];
    bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
    bytes
}

fn sample_jpeg_bytes() -> Vec<u8> {
    vec![
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x18, 0x00, 0x20, 0x03, 0x01, 0x11, 0x00,
        0xFF, 0xD9,
    ]
}

fn sample_webp_bytes() -> Vec<u8> {
    vec![
        b'R', b'I', b'F', b'F', 0x16, 0x00, 0x00, 0x00, b'W', b'E', b'B', b'P', b'V', b'P', b'8',
        b'X', 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 63, 0, 0, 47, 0, 0,
    ]
}

fn sample_gif_bytes() -> Vec<u8> {
    vec![
        b'G', b'I', b'F', b'8', b'9', b'a', 0x04, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x3B,
    ]
}

#[tokio::test]
async fn read_file_requires_image_blob_recorder_and_enforces_byte_cap() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    let png = sample_png_bytes();
    let jpeg = sample_jpeg_bytes();
    let webp = sample_webp_bytes();
    let gif = sample_gif_bytes();
    proxy.insert_bytes("assets/logo.png", png.clone());
    proxy.insert_bytes("assets/photo.jpg", jpeg.clone());
    proxy.insert_bytes("assets/banner.webp", webp.clone());
    proxy.insert_bytes("assets/anim.gif", gif.clone());
    let proxy = Arc::new(proxy);

    // 1. Without an attached `ImageBlobRecorder`, `read_file` MUST fail closed instead of
    //    emitting an unbacked `ImageRef` that poisons later provider turns.
    for tool_name in ["ReadFileTool", "ObservableReadFileTool"] {
        let err = if tool_name == "ReadFileTool" {
            ReadFileTool
                .execute(
                    make_invocation(serde_json::json!({ "path": "assets/logo.png" }), 5),
                    make_ctx(proxy.clone()),
                )
                .await
                .expect_err("ReadFileTool without recorder must refuse ImageRef")
        } else {
            ObservableReadFileTool::new()
                .execute(
                    make_invocation(serde_json::json!({ "path": "assets/logo.png" }), 5),
                    make_ctx(proxy.clone()),
                )
                .await
                .expect_err("ObservableReadFileTool without recorder must refuse ImageRef")
        };
        assert!(
            matches!(err, SdkError::CapabilityDenied(ref msg) if msg.contains("cannot show images")),
            "{tool_name}: expected CapabilityDenied explaining images unsupported, got {err:?}"
        );
    }

    // 2. With an attached `ImageBlobRecorder`, all four raster formats persist and resolve cleanly.
    let blob_store = Arc::new(Mutex::new(InMemoryImagePayloadResolver::new()));
    let store_clone = Arc::clone(&blob_store);
    let tool = ObservableReadFileTool::new()
        .with_default_hashline(true)
        .with_image_blob_recorder(Arc::new(move |blob_ref, _media_type, bytes| {
            store_clone
                .lock()
                .unwrap()
                .insert(blob_ref.clone(), bytes.to_vec());
            Ok(())
        }));

    for (path, expected_mime, expected_w, expected_h, raw_bytes) in [
        ("assets/logo.png", AllowedImageMime::Png, 16, 8, &png),
        ("assets/photo.jpg", AllowedImageMime::Jpeg, 32, 24, &jpeg),
        ("assets/banner.webp", AllowedImageMime::Webp, 64, 48, &webp),
        ("assets/anim.gif", AllowedImageMime::Gif, 4, 2, &gif),
    ] {
        let out = tool
            .execute(
                make_invocation_for_tool(&tool, serde_json::json!({ "path": path }), 5),
                make_ctx(proxy.clone()),
            )
            .await
            .expect("raster image read with recorder must succeed");

        assert_eq!(out.details_json["encoding"], "image");
        assert_eq!(out.details_json["media_type"], expected_mime.as_mime_str());
        assert_eq!(out.details_json["width"], expected_w);
        assert_eq!(out.details_json["height"], expected_h);
        assert_eq!(out.artifacts.len(), 1);
        assert_eq!(out.artifacts[0].byte_size, raw_bytes.len() as u64);

        let expected_blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(raw_bytes));
        assert!(out.content_blocks.iter().any(|block| {
            matches!(
                block,
                ContentBlock::ImageRef { blob_ref, media_type }
                    if *blob_ref == expected_blob_ref
                        && media_type == expected_mime.as_mime_str()
            )
        }));

        let resolver_snapshot = blob_store.lock().unwrap().clone();
        let encoded = resolve_and_encode_image_ref(
            &expected_blob_ref,
            expected_mime.as_mime_str(),
            &resolver_snapshot,
            None,
        )
        .expect("provider media resolver must decode ImageRef recorded by read_file");
        assert_eq!(encoded.media_type(), expected_mime);
        assert_eq!(encoded.raw_byte_len(), raw_bytes.len());
    }

    // 3. Tight image byte cap rejects oversized raster image fail-closed.
    let tight_tool = ObservableReadFileTool::new()
        .with_max_image_bytes(16)
        .with_image_blob_recorder(Arc::new(|_, _, _| Ok(())));
    let oversized_err = tight_tool
        .execute(
            make_invocation_for_tool(
                &tight_tool,
                serde_json::json!({ "path": "assets/logo.png" }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect_err("image exceeding max_image_bytes must fail closed");
    assert!(
        matches!(oversized_err, SdkError::InvalidArgument(ref msg) if msg.contains("exceeds maximum image read size"))
    );
}

struct BlocksUriHandler;

#[async_trait]
impl InternalUriResolver for BlocksUriHandler {
    async fn resolve(
        &self,
        uri: &ParsedInternalUri,
        _invocation: &ToolInvocation,
        _ctx: &ToolExecutionContext,
    ) -> Result<ResolvedInternalResource, SdkError> {
        let block = ContentBlock::Text {
            text: "block".to_owned(),
        };
        Ok(ResolvedInternalResource::blocks(
            uri.canonical_uri.clone(),
            "text/plain",
            vec![block],
        ))
    }
}

#[tokio::test]
async fn read_file_rejects_line_selection_of_internal_uri_blocks() {
    let proxy = Arc::new(EnhancedMockProxy::new(&["workspace"], 5));
    let registry =
        InternalUriRegistry::new().register(InternalUriScheme::Help, Arc::new(BlocksUriHandler));
    let tool = ObservableReadFileTool::new().with_uri_resolver(Arc::new(registry));
    let read = |arguments| {
        tool.execute(
            make_invocation_for_tool(&tool, arguments, 5),
            make_ctx(proxy.clone()),
        )
    };

    let whole = read(serde_json::json!({ "path": "help://topic" })).await;
    assert_eq!(text_of(&whole.unwrap()), "block");
    for arguments in [
        serde_json::json!({ "path": "help://topic:1-5" }),
        serde_json::json!({ "path": "help://topic:conflicts" }),
        serde_json::json!({ "path": "help://topic", "offset_line": 2 }),
        serde_json::json!({ "path": "help://topic", "limit_lines": 2 }),
    ] {
        let result = read(arguments.clone()).await;
        assert!(
            matches!(result, Err(SdkError::InvalidArgument(_))),
            "{arguments}: {result:?}"
        );
    }
}

struct EchoUriHandler {
    label: &'static str,
}

#[async_trait]
impl InternalUriResolver for EchoUriHandler {
    async fn resolve(
        &self,
        uri: &ParsedInternalUri,
        _invocation: &ToolInvocation,
        _ctx: &ToolExecutionContext,
    ) -> Result<ResolvedInternalResource, SdkError> {
        let mut resource = ResolvedInternalResource::text(
            uri.canonical_uri.clone(),
            format!(
                "{}:line1\n{}:target={}\n{}:line3\n",
                self.label, self.label, uri.target, self.label
            ),
        );
        resource.metadata = serde_json::json!({ "handler": self.label });
        Ok(resource)
    }
}

#[tokio::test]
async fn read_file_dispatches_registered_internal_uri_schemes_and_omits_unregistered_from_schema() {
    let proxy = Arc::new(EnhancedMockProxy::new(&["workspace"], 5));

    // Default descriptor without a URI resolver must NOT advertise unregistered schemes.
    let plain_desc = ReadFileTool.descriptor();
    assert!(!plain_desc.description.contains("help://"));
    assert!(!plain_desc.description.contains("mcp://"));

    for scheme in InternalUriScheme::ALL {
        let uri = format!("{}://sample/item", scheme.as_str());
        let err = ReadFileTool
            .execute(
                make_invocation(serde_json::json!({ "path": uri }), 5),
                make_ctx(proxy.clone()),
            )
            .await
            .expect_err("unregistered internal URI scheme must fail closed");
        assert!(
            matches!(err, SdkError::CapabilityDenied(ref msg) if msg.contains("not registered")),
            "expected CapabilityDenied for {scheme}, got {err:?}"
        );
    }

    let unknown_err = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "http://example.com/doc" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("unknown URI scheme must fail closed");
    assert!(matches!(unknown_err, SdkError::InvalidArgument(_)));

    let mut registry = InternalUriRegistry::new();
    for (scheme, label) in [
        (InternalUriScheme::Help, "help"),
        (InternalUriScheme::Skill, "skill"),
        (InternalUriScheme::Local, "local"),
        (InternalUriScheme::Spill, "spill"),
        (InternalUriScheme::Mcp, "mcp"),
        (InternalUriScheme::Proc, "proc"),
        (InternalUriScheme::Rule, "rule"),
        (InternalUriScheme::Memory, "memory"),
    ] {
        registry = registry.register(scheme, Arc::new(EchoUriHandler { label }));
    }

    let tool = ObservableReadFileTool::new().with_uri_resolver(Arc::new(registry));
    let full_desc = tool.descriptor();
    assert!(full_desc.description.contains("`help://`"));
    assert!(full_desc.description.contains("`memory://`"));

    for scheme in InternalUriScheme::ALL {
        let uri = format!("{}://topic/alpha", scheme.as_str());
        let out = tool
            .execute(
                make_invocation_for_tool(&tool, serde_json::json!({ "path": uri }), 5),
                make_ctx(proxy.clone()),
            )
            .await
            .expect("registered internal URI must resolve");
        assert_eq!(out.details_json["scheme"], scheme.as_str());
        assert_eq!(
            out.details_json["uri"],
            format!("{}://topic/alpha", scheme.as_str())
        );
        assert_eq!(out.details_json["handler"], scheme.as_str());
        assert!(text_of(&out).contains(&format!("{}:target=topic/alpha", scheme.as_str())));
    }

    let spill_slice = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "spill://call-42/stdout.log:2-3:raw" }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("internal URI with :2-3:raw must succeed");
    assert_eq!(
        text_of(&spill_slice),
        "spill:target=call-42/stdout.log\nspill:line3"
    );

    let proc_tail = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "proc://bg-1/out:-1" }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("internal URI with tail selector must succeed");
    assert!(text_of(&proc_tail).contains("3:proc:line3"));

    let partial_registry = InternalUriRegistry::new().register(
        InternalUriScheme::Help,
        Arc::new(EchoUriHandler { label: "help" }),
    );
    let partial_tool = ObservableReadFileTool::new().with_uri_resolver(Arc::new(partial_registry));
    let partial_desc = partial_tool.descriptor();
    assert!(partial_desc.description.contains("`help://`"));
    assert!(!partial_desc.description.contains("`memory://`"));
    let denied = partial_tool
        .execute(
            make_invocation_for_tool(
                &partial_tool,
                serde_json::json!({ "path": "memory://secret" }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect_err("unregistered scheme in partial registry must fail closed");
    assert!(matches!(denied, SdkError::CapabilityDenied(_)));
}

#[test]
fn read_list_glob_grep_invocation_footprints_and_capabilities_align_on_workspace() {
    let read_args = serde_json::json!({ "path": "src/a.rs:10-20" });
    let list_args = serde_json::json!({ "path": "src" });

    let read_fp = ReadFileTool.invocation_footprint(&read_args).unwrap();
    let obs_read_fp = ObservableReadFileTool::new()
        .invocation_footprint(&read_args)
        .unwrap();
    let list_fp = ListDirTool.invocation_footprint(&list_args).unwrap();
    let glob_fp = GlobTool::new()
        .invocation_footprint(&serde_json::json!({}))
        .unwrap();
    let grep_fp = GrepTool::new()
        .invocation_footprint(&serde_json::json!({ "pattern": "a" }))
        .unwrap();

    for (label, fp) in [
        ("read_file", &read_fp),
        ("observable_read_file", &obs_read_fp),
        ("list_dir", &list_fp),
        ("glob", &glob_fp),
        ("grep", &grep_fp),
    ] {
        assert_eq!(fp.read_resources[0].as_str(), "workspace", "{label}");
        assert_eq!(fp.write_resources, [] as [ResourceHandleId; 0], "{label}");
    }

    for caps in [
        ReadFileTool.invocation_capabilities(&read_args).unwrap(),
        ObservableReadFileTool::new()
            .invocation_capabilities(&read_args)
            .unwrap(),
    ] {
        assert_eq!(caps.len(), 1);
        match &caps[0] {
            CapabilitySpec::FsRead {
                root_handle,
                subpath,
                constraints,
            } => {
                assert_eq!(root_handle.as_str(), "workspace");
                assert_eq!(
                    subpath.as_ref().map(RelativeResourcePath::as_str),
                    Some("src/a.rs")
                );
                assert!(!constraints.allow_list_dir);
            }
            other => panic!("expected FsRead, got {other:?}"),
        }
    }

    let custom_args = serde_json::json!({ "root_handle": "extra-1", "path": "docs/readme.md" });
    let custom_fp: ConflictFootprint = ReadFileTool.invocation_footprint(&custom_args).unwrap();
    assert_eq!(custom_fp.read_resources[0].as_str(), "extra-1");
    let custom_caps = ReadFileTool.invocation_capabilities(&custom_args).unwrap();
    assert!(matches!(
        &custom_caps[0],
        CapabilitySpec::FsRead { root_handle, .. } if root_handle.as_str() == "extra-1"
    ));

    let uri_args = serde_json::json!({ "path": "help://topic/intro:1-5" });
    assert!(ReadFileTool.invocation_footprint(&uri_args).is_none());
    assert!(
        ObservableReadFileTool::new()
            .invocation_footprint(&uri_args)
            .is_none()
    );
    assert_eq!(
        ReadFileTool.invocation_capabilities(&uri_args).unwrap(),
        Vec::<CapabilitySpec>::new()
    );
    assert_eq!(
        ObservableReadFileTool::new()
            .invocation_capabilities(&uri_args)
            .unwrap(),
        Vec::<CapabilitySpec>::new()
    );

    let list_caps = ListDirTool.invocation_capabilities(&list_args).unwrap();
    assert_eq!(list_caps.len(), 1);
    assert!(matches!(
        &list_caps[0],
        CapabilitySpec::FsRead {
            root_handle,
            subpath: Some(sub),
            constraints,
        } if root_handle.as_str() == "workspace"
            && sub.as_str() == "src"
            && constraints.allow_list_dir
    ));
}

#[tokio::test]
async fn read_file_whole_file_truncation_updates_bytes_read_and_observer_lines() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    let plain_text = "line1\nline2\nline3\nline4\n";
    let notebook_json = serde_json::json!({
        "cells": [
            { "cell_type": "code", "metadata": {}, "outputs": [], "source": ["a = 1\n", "b = 2\n", "c = 3\n"] }
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5
    })
    .to_string();
    proxy.insert_text("src/demo.rs", plain_text);
    proxy.insert_text("notes/fake.png", plain_text);
    proxy.insert_text("notebooks/demo.ipynb", &notebook_json);
    let proxy = Arc::new(proxy);

    let observed = Arc::new(Mutex::new(Vec::<Option<Vec<u32>>>::new()));
    let obs_clone = Arc::clone(&observed);
    let tool = ObservableReadFileTool::new().with_observer(Arc::new(move |_, _, lines| {
        obs_clone.lock().unwrap().push(lines.map(<[u32]>::to_vec));
    }));

    let raw_trunc = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "src/demo.rs:raw", "max_bytes": 8 }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect(":raw truncated read must succeed");
    assert_eq!(text_of(&raw_trunc), "line1\nli");
    assert_eq!(raw_trunc.details_json["truncated"], true);
    assert_eq!(raw_trunc.details_json["bytes_read"], 8);
    assert_eq!(
        raw_trunc.details_json["total_size_bytes"],
        plain_text.len() as u64
    );

    let fake_img_trunc = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "notes/fake.png", "max_bytes": 12 }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("text file with .png extension truncated read must succeed");
    assert_eq!(text_of(&fake_img_trunc), "line1\nline2\n");
    assert_eq!(fake_img_trunc.details_json["truncated"], true);
    assert_eq!(fake_img_trunc.details_json["bytes_read"], 12);

    // Truncated notebook cell view cuts cleanly on a line boundary, appends an explicit notice
    // pointing to `hashline: true`, and does NOT call the edit observer.
    let nb_trunc = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "notebooks/demo.ipynb", "max_bytes": 23 }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("truncated notebook read must succeed");
    assert_eq!(nb_trunc.details_json["truncated"], true);
    let nb_text = text_of(&nb_trunc);
    assert!(
        nb_text.starts_with("# %% [code] cell:0\n… (notebook cell view truncated"),
        "expected line-boundary cut with truncation notice, got: {nb_text:?}"
    );
    assert!(
        nb_text.contains("hashline: true"),
        "notice must guide caller to hashline: true for editing: {nb_text:?}"
    );
    assert!(
        nb_text.len() <= 23 + 256,
        "truncated notebook view + notice exceeded bound: {}",
        nb_text.len()
    );
    assert_eq!(nb_trunc.details_json["bytes_read"], nb_text.len() as u64);

    let seen = observed.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0], Some(vec![1]));
    assert_eq!(seen[1], Some(vec![1, 2]));
}

struct StaticInternalHandler {
    text: String,
    blocks: bool,
}

#[async_trait]
impl InternalUriResolver for StaticInternalHandler {
    async fn resolve(
        &self,
        uri: &ParsedInternalUri,
        _invocation: &ToolInvocation,
        _ctx: &ToolExecutionContext,
    ) -> Result<ResolvedInternalResource, SdkError> {
        if self.blocks {
            Ok(ResolvedInternalResource::blocks(
                uri.canonical_uri.clone(),
                "text/plain",
                vec![ContentBlock::Text {
                    text: self.text.clone(),
                }],
            ))
        } else {
            Ok(ResolvedInternalResource::text(
                uri.canonical_uri.clone(),
                self.text.clone(),
            ))
        }
    }
}

#[tokio::test]
async fn read_file_internal_uri_applies_byte_offset_and_rejects_invalid_combinations() {
    let proxy = Arc::new(EnhancedMockProxy::new(&["workspace"], 5));
    let registry = InternalUriRegistry::new()
        .register(
            InternalUriScheme::Help,
            Arc::new(StaticInternalHandler {
                text: "0123456789abcdef\nsecond line\n".to_owned(),
                blocks: false,
            }),
        )
        .register(
            InternalUriScheme::Spill,
            Arc::new(StaticInternalHandler {
                text: "aäb".to_owned(),
                blocks: false,
            }),
        )
        .register(
            InternalUriScheme::Mcp,
            Arc::new(StaticInternalHandler {
                text: "block-payload".to_owned(),
                blocks: true,
            }),
        );

    let tool = ObservableReadFileTool::new()
        .with_default_hashline(true)
        .with_uri_resolver(Arc::new(registry));

    let sliced = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({
                    "path": "help://manual",
                    "offset": 10,
                    "max_bytes": 6
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("internal URI byte offset read must succeed");
    assert_eq!(text_of(&sliced), "abcdef");
    assert_eq!(sliced.details_json["offset"], 10);
    assert_eq!(sliced.details_json["bytes_read"], 6);
    assert_eq!(sliced.details_json["truncated"], true);
    assert_eq!(sliced.details_json["format"], "raw");

    let raw_tail = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({
                    "path": "help://manual:raw",
                    "offset": 17,
                    "max_bytes": 64
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("internal URI :raw offset read must succeed");
    assert_eq!(text_of(&raw_tail), "second line\n");
    assert_eq!(raw_tail.details_json["offset"], 17);
    assert_eq!(raw_tail.details_json["bytes_read"], 12);
    assert_eq!(raw_tail.details_json["truncated"], false);

    let utf8_mid = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "spill://utf8", "offset": 1, "max_bytes": 2 }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("char-boundary offset must succeed");
    assert_eq!(text_of(&utf8_mid), "ä");
    assert_eq!(utf8_mid.details_json["bytes_read"], 2);
    assert_eq!(utf8_mid.details_json["truncated"], true);

    let bad_boundary = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "spill://utf8", "offset": 2, "max_bytes": 2 }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("mid-UTF-8-char offset must fail closed");
    assert!(matches!(bad_boundary, SdkError::InvalidArgument(_)));

    let past_eof = tool
        .execute(
            make_invocation_for_tool(
                &tool,
                serde_json::json!({ "path": "help://manual", "offset": 999 }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("offset past EOF must succeed cleanly");
    assert_eq!(text_of(&past_eof), "");
    assert_eq!(past_eof.details_json["bytes_read"], 0);
    assert_eq!(past_eof.details_json["truncated"], false);

    for invalid_args in [
        serde_json::json!({ "path": "help://manual", "offset": 5, "hashline": true }),
        serde_json::json!({ "path": "help://manual", "offset": 5, "offset_line": 1 }),
        serde_json::json!({ "path": "help://manual:1-2", "offset": 5 }),
        serde_json::json!({ "path": "mcp://resource", "offset": 5 }),
    ] {
        let err = tool
            .execute(
                make_invocation_for_tool(&tool, invalid_args.clone(), 5),
                make_ctx(proxy.clone()),
            )
            .await
            .expect_err("invalid internal URI offset combination must fail closed");
        assert!(
            matches!(err, SdkError::InvalidArgument(_)),
            "expected InvalidArgument for {invalid_args}, got {err:?}"
        );
    }
}
