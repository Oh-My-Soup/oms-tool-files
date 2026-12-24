//! Integration tests for brokered and confined-local `glob` tool behavior.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, AuthorizationBinding, BranchId, CapabilityEpoch, ContentBlock, ContentDigest,
    LeaseEpoch, LogicalCallId, PolicyEpoch, RelativeResourcePath, ResourceHandleId, SessionId,
    ToolInvocation, TurnId,
};
use oms_platform_fs_safe::SafeDir;
use oms_sdk::{
    CancelSignal, EarlierSettled, HostCapProxy, HostFsEntryKind, HostFsGlobEntry,
    HostFsGlobRequest, HostFsGlobResponse, HostFsListRequest, HostFsListResponse,
    HostFsReadRequest, HostFsReadResponse, HostFsStatRequest, HostFsStatResponse, ProgressReporter,
    SdkError, Tool, ToolExecutionContext,
};
use oms_tool_files::GlobTool;

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(label: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "oms-tool-files-glob-{label}-{}-{nanos}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        drop(fs::remove_dir_all(&self.path));
    }
}

struct MockEntry {
    kind: HostFsEntryKind,
    byte_size: u64,
    mtime_ms: Option<u64>,
}

struct MockGlobBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    entries: BTreeMap<String, MockEntry>,
    force_truncated: bool,
}

impl MockGlobBroker {
    fn new(allowed_root: &str, expected_lease: u64) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(expected_lease),
            entries: BTreeMap::new(),
            force_truncated: false,
        }
    }

    fn add_file(&mut self, path: &str, size: u64, mtime_ms: Option<u64>) {
        self.entries.insert(
            path.to_owned(),
            MockEntry {
                kind: HostFsEntryKind::File,
                byte_size: size,
                mtime_ms,
            },
        );
    }

    fn add_dir(&mut self, path: &str, mtime_ms: Option<u64>) {
        self.entries.insert(
            path.to_owned(),
            MockEntry {
                kind: HostFsEntryKind::Directory,
                byte_size: 0,
                mtime_ms,
            },
        );
    }
}

#[async_trait]
impl HostCapProxy for MockGlobBroker {
    async fn fs_read(&self, _req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        Err(SdkError::CapabilityDenied("unused".into()))
    }

    async fn fs_list(&self, _req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        Ok(HostFsListResponse {
            entries: Vec::new(),
            truncated: false,
        })
    }

    async fn fs_stat(&self, req: HostFsStatRequest) -> Result<HostFsStatResponse, SdkError> {
        if req.root_handle != self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        let Some(entry) = self.entries.get(req.relative_path.as_str()) else {
            return Ok(HostFsStatResponse {
                exists: false,
                kind: None,
                byte_size: 0,
                readonly: false,
                modified_unix_ms: None,
            });
        };
        Ok(HostFsStatResponse {
            exists: true,
            kind: Some(entry.kind),
            byte_size: entry.byte_size,
            readonly: false,
            modified_unix_ms: entry.mtime_ms,
        })
    }

    async fn fs_glob(&self, req: HostFsGlobRequest) -> Result<HostFsGlobResponse, SdkError> {
        if req.root_handle != self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        let mut results = Vec::new();
        for (path, entry) in &self.entries {
            results.push(HostFsGlobEntry {
                relative_path: RelativeResourcePath::parse(path).unwrap(),
                kind: entry.kind,
                byte_size: entry.byte_size,
            });
        }
        let max = req.max_results as usize;
        let truncated = self.force_truncated || results.len() > max;
        results.truncate(max);
        Ok(HostFsGlobResponse {
            entries: results,
            truncated,
        })
    }
}

fn make_invocation(arguments_json: serde_json::Value, lease_epoch: u64) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::new(1),
        tool_id: "glob".to_owned(),
        arguments_json,
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: Some(AuthorizationBinding {
            module_digest: ArtifactDigest::sha256_of(b"oms-tool-files"),
            tool_id: "glob".to_owned(),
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

fn text_of(output: &oms_contracts::ToolOutput) -> &str {
    match &output.content_blocks[0] {
        ContentBlock::Text { text } => text,
        other => panic!("expected text block, got {other:?}"),
    }
}

#[tokio::test]
async fn glob_ranks_brokered_results_by_mtime_recency_and_reports_truncation() {
    let mut broker = MockGlobBroker::new("workspace", 5);
    broker.add_file("src/oldest.rs", 10, Some(1_000));
    broker.add_file("src/newest.rs", 20, Some(9_000));
    broker.add_file("src/tie_b.rs", 15, Some(5_000));
    broker.add_file("src/tie_a.rs", 15, Some(5_000));
    broker.add_file("src/no_mtime.rs", 5, None);
    let proxy = Arc::new(broker);

    let full = GlobTool::new()
        .execute(
            make_invocation(serde_json::json!({ "pattern": "**/*.rs" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("brokered glob must succeed");

    let paths: Vec<&str> = full.details_json["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["path"].as_str().unwrap())
        .collect();
    assert_eq!(
        paths,
        vec![
            "src/newest.rs",
            "src/tie_a.rs",
            "src/tie_b.rs",
            "src/oldest.rs",
            "src/no_mtime.rs"
        ]
    );
    assert_eq!(full.details_json["ranked_by_mtime"], true);
    assert_eq!(full.details_json["truncated"], false);

    // Bounded max_results truncates and surfaces partial-result notice.
    let truncated = GlobTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "**/*.rs",
                    "max_results": 2
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("truncated glob must succeed");

    assert_eq!(truncated.details_json["entry_count"], 2);
    assert_eq!(truncated.details_json["total_matched"], 5);
    assert_eq!(truncated.details_json["truncated"], true);
    assert_eq!(truncated.details_json["limit_reason"], "max_results");
    assert!(text_of(&truncated).contains("Showing 2 of 5"));
}

#[tokio::test]
async fn glob_filters_by_file_type_hidden_and_bang_exclusions() {
    let mut broker = MockGlobBroker::new("workspace", 5);
    broker.add_dir("src", Some(100));
    broker.add_file("src/lib.rs", 42, Some(200));
    broker.add_file("src/.hidden.rs", 12, Some(300));
    broker.add_file("target/debug/out.rs", 99, Some(400));
    let proxy = Arc::new(broker);

    // Default include_hidden=false hides dotfiles; `!target` excludes target dir.
    let files_only = GlobTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "**/*.rs;!target",
                    "file_type": "file"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("file_type=file glob must succeed");
    assert_eq!(files_only.details_json["entry_count"], 1);
    assert_eq!(files_only.details_json["entries"][0]["path"], "src/lib.rs");

    // `include_hidden: true` surfaces `src/.hidden.rs`.
    let with_hidden = GlobTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "**/*.rs;!target",
                    "include_hidden": true,
                    "file_type": "file"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("include_hidden glob must succeed");
    assert_eq!(with_hidden.details_json["entry_count"], 2);

    // `file_type: "dir"` returns only directories formatted with trailing `/`.
    let dirs_only = GlobTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "file_type": "dir"
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("file_type=dir glob must succeed");
    assert_eq!(dirs_only.details_json["entry_count"], 1);
    assert_eq!(text_of(&dirs_only), "src/");
}

#[tokio::test]
async fn glob_confined_local_walk_respects_gitignore_hidden_exclusions_and_scoped_subdir() {
    let dir = TempWorkspace::new("walk");
    fs::create_dir_all(dir.path().join("crates/core")).unwrap();
    fs::create_dir_all(dir.path().join("ignored_dir")).unwrap();
    fs::write(dir.path().join(".gitignore"), "ignored_dir/\n*.log\n").unwrap();
    fs::write(dir.path().join("crates/core/lib.rs"), "pub fn a() {}\n").unwrap();
    fs::write(dir.path().join("crates/core/gen.rs"), "pub fn b() {}\n").unwrap();
    fs::write(dir.path().join("crates/core/.env"), "SECRET=1\n").unwrap();
    fs::write(dir.path().join("ignored_dir/skip.rs"), "ignored\n").unwrap();
    fs::write(dir.path().join("debug.log"), "log\n").unwrap();

    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());
    let tool = GlobTool::new()
        .with_direct_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);
    let deny_proxy = Arc::new(oms_sdk::DenyAllHostCapProxy::new("direct-local"));

    // Scoped to `crates/core` excluding `gen.rs`, respecting `.gitignore` and hiding dotfiles.
    let scoped = tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "path": "crates/core",
                    "pattern": "*.rs;!gen.rs",
                    "file_type": "file"
                }),
                1,
            ),
            make_ctx(deny_proxy.clone()),
        )
        .await
        .expect("scoped confined glob must succeed");
    assert_eq!(scoped.details_json["entry_count"], 1);
    assert_eq!(
        scoped.details_json["entries"][0]["path"],
        "crates/core/lib.rs"
    );

    // Root search with `respect_gitignore: false` finds `ignored_dir/skip.rs` and `debug.log`.
    let unignored = tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "**/*.log;**/skip.rs",
                    "respect_gitignore": false,
                    "file_type": "file"
                }),
                1,
            ),
            make_ctx(deny_proxy),
        )
        .await
        .expect("respect_gitignore=false confined glob must succeed");
    let found_paths: Vec<&str> = unignored.details_json["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["path"].as_str().unwrap())
        .collect();
    assert!(found_paths.contains(&"debug.log"));
    assert!(found_paths.contains(&"ignored_dir/skip.rs"));
}

#[tokio::test]
async fn glob_rejects_traversal_malformed_patterns_and_propagates_stale_epoch() {
    let dir = TempWorkspace::new("failclosed");
    fs::write(dir.path().join("ok.rs"), "").unwrap();
    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());

    let broker = Arc::new(MockGlobBroker::new("workspace", 5));
    let tool =
        GlobTool::new().with_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);

    // Stale lease epoch fails closed (never silently falls back to local SafeDir).
    let stale_err = tool
        .execute(
            make_invocation(serde_json::json!({ "pattern": "**/*.rs" }), 99),
            make_ctx(broker.clone()),
        )
        .await
        .expect_err("stale lease epoch must fail closed");
    assert!(matches!(stale_err, SdkError::StaleEpoch(_)));

    // Traversal path, zero max_results, and malformed glob syntax fail closed.
    for bad_args in [
        serde_json::json!({ "path": "../outside" }),
        serde_json::json!({ "max_results": 0 }),
        serde_json::json!({ "pattern": "[unclosed" }),
        serde_json::json!({ "pattern": "!" }),
    ] {
        let err = tool
            .execute(
                make_invocation(bad_args.clone(), 5),
                make_ctx(broker.clone()),
            )
            .await
            .expect_err("invalid glob input must fail");
        assert!(
            matches!(err, SdkError::Contract(_) | SdkError::InvalidArgument(_)),
            "unexpected error for {bad_args}: {err:?}"
        );
    }
}
