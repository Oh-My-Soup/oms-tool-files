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
    ArtifactDigest, AuthorizationBinding, BranchId, CapabilityEpoch, CapabilitySpec, ContentBlock,
    ContentDigest, FsConstraints, LeaseEpoch, LogicalCallId, PolicyEpoch, RelativeResourcePath,
    ResourceHandleId, SessionId, ToolInvocation, TurnId,
};
use oms_platform_fs_safe::{SafeDir, glob_match};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, HostCapProxy, HostFsEntryKind,
    HostFsGlobEntry, HostFsGlobRequest, HostFsGlobResponse, HostFsListRequest, HostFsListResponse,
    HostFsReadRequest, HostFsReadResponse, HostFsStatRequest, HostFsStatResponse, ProgressReporter,
    SdkError, Tool, ToolExecutionContext,
};
use oms_tool_files::{GlobFilterSet, GlobTool};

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
    expected_policy: PolicyEpoch,
    expected_capability: CapabilityEpoch,
    entries: BTreeMap<String, MockEntry>,
    force_truncated: bool,
    recorded_patterns: std::sync::Mutex<Vec<String>>,
}

impl MockGlobBroker {
    fn new(allowed_root: &str, expected_lease: u64) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(expected_lease),
            expected_policy: PolicyEpoch::initial(),
            expected_capability: CapabilityEpoch::initial(),
            entries: BTreeMap::new(),
            force_truncated: false,
            recorded_patterns: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn validate(
        &self,
        root_handle: &ResourceHandleId,
        lease_epoch: LeaseEpoch,
        policy_epoch: PolicyEpoch,
        capability_epoch: CapabilityEpoch,
    ) -> Result<(), SdkError> {
        if root_handle != &self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        if policy_epoch != self.expected_policy {
            return Err(SdkError::StaleEpoch("stale policy_epoch".into()));
        }
        if capability_epoch != self.expected_capability {
            return Err(SdkError::StaleEpoch("stale capability_epoch".into()));
        }
        Ok(())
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

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        self.validate(
            &req.root_handle,
            req.lease_epoch,
            req.policy_epoch,
            req.capability_epoch,
        )?;
        Ok(HostFsListResponse {
            entries: Vec::new(),
            truncated: false,
        })
    }

    async fn fs_stat(&self, req: HostFsStatRequest) -> Result<HostFsStatResponse, SdkError> {
        self.validate(
            &req.root_handle,
            req.lease_epoch,
            req.policy_epoch,
            req.capability_epoch,
        )?;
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
        self.validate(
            &req.root_handle,
            req.lease_epoch,
            req.policy_epoch,
            req.capability_epoch,
        )?;
        self.recorded_patterns
            .lock()
            .unwrap()
            .push(req.pattern.clone());

        let anchor = req.relative_path.as_str();
        let mut results = Vec::new();
        for (path, entry) in &self.entries {
            if !req.include_hidden
                && path
                    .split('/')
                    .any(|segment| segment.starts_with('.') && segment.len() > 1)
            {
                continue;
            }
            let relative_to_anchor = if anchor.is_empty() {
                path.as_str()
            } else {
                let Some(rest) = path
                    .strip_prefix(anchor)
                    .and_then(|tail| tail.strip_prefix('/'))
                else {
                    continue;
                };
                rest
            };
            // Mirrors `oms-security-runtime::fs_broker::search::glob_under_root` exact matching.
            if !glob_match(&req.pattern, relative_to_anchor) {
                continue;
            }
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

/// Minimal `HostCapProxy` that inherits default `fs_glob` ("`fs_glob` is not supported") while
/// enforcing fencing epochs, `root_handle`, `allow_list_dir`, and `allow_subdirectories` on `fs_list`.
struct MinimalListOnlyBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    expected_policy: PolicyEpoch,
    expected_capability: CapabilityEpoch,
    allow_list_dir: bool,
    allow_subdirectories: bool,
}

impl MinimalListOnlyBroker {
    fn new(allowed_root: &str, lease: u64, policy: u64, capability: u64) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(lease),
            expected_policy: PolicyEpoch::new(policy),
            expected_capability: CapabilityEpoch::new(capability),
            allow_list_dir: true,
            allow_subdirectories: true,
        }
    }
}

#[async_trait]
impl HostCapProxy for MinimalListOnlyBroker {
    async fn fs_read(&self, _req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        Err(SdkError::CapabilityDenied("read unused".into()))
    }

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        if req.root_handle != self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        if req.policy_epoch != self.expected_policy {
            return Err(SdkError::StaleEpoch("stale policy_epoch".into()));
        }
        if req.capability_epoch != self.expected_capability {
            return Err(SdkError::StaleEpoch("stale capability_epoch".into()));
        }
        if !self.allow_list_dir {
            return Err(SdkError::CapabilityDenied("allow_list_dir is false".into()));
        }
        if !self.allow_subdirectories && !req.relative_path.is_root() {
            return Err(SdkError::CapabilityDenied(
                "allow_subdirectories is false".into(),
            ));
        }
        Ok(HostFsListResponse {
            entries: Vec::new(),
            truncated: false,
        })
    }
}

fn make_invocation_with_epochs(
    arguments_json: serde_json::Value,
    lease_epoch: u64,
    policy_epoch: u64,
    capability_epoch: u64,
) -> ToolInvocation {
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
            policy_epoch: PolicyEpoch::new(policy_epoch),
            capability_epoch: CapabilityEpoch::new(capability_epoch),
        }),
        granted_capabilities: Vec::new(),
    }
}

fn make_invocation(arguments_json: serde_json::Value, lease_epoch: u64) -> ToolInvocation {
    make_invocation_with_epochs(arguments_json, lease_epoch, 1, 1)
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
    let auth_proxy = Arc::new(MinimalListOnlyBroker::new("workspace", 1, 1, 1));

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
            make_ctx(auth_proxy.clone()),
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
            make_ctx(auth_proxy),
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

#[tokio::test]
async fn glob_direct_and_fallback_confined_roots_fail_closed_without_broker_authorization() {
    let dir = TempWorkspace::new("auth-fence");
    fs::create_dir_all(dir.path().join("sub")).unwrap();
    fs::write(dir.path().join("sub/secret.rs"), "pub fn secret() {}\n").unwrap();
    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());

    let direct_tool = GlobTool::new().with_direct_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );
    let fallback_tool =
        GlobTool::new().with_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);

    // 1. Direct confined root MUST fail closed against DenyAllHostCapProxy.
    let deny_proxy = Arc::new(DenyAllHostCapProxy::new("denied-by-host"));
    let denied = direct_tool
        .execute(
            make_invocation_with_epochs(serde_json::json!({ "pattern": "**/*.rs" }), 5, 2, 3),
            make_ctx(deny_proxy),
        )
        .await
        .expect_err("direct confined root must fail closed against DenyAllHostCapProxy");
    assert!(matches!(denied, SdkError::CapabilityDenied(_)));

    // 2. Both Direct and FallbackWhenUnsupported MUST prove all three fencing epochs and root
    //    grants via `HostCapProxy::fs_list` even when default `fs_glob` returns "not supported".
    let epoch_proxy = Arc::new(MinimalListOnlyBroker::new("workspace", 5, 2, 3));
    for tool in [&direct_tool, &fallback_tool] {
        for (lease, policy, cap) in [(4, 2, 3), (5, 1, 3), (5, 2, 2)] {
            let err = tool
                .execute(
                    make_invocation_with_epochs(
                        serde_json::json!({ "pattern": "**/*.rs" }),
                        lease,
                        policy,
                        cap,
                    ),
                    make_ctx(epoch_proxy.clone()),
                )
                .await
                .expect_err("stale fencing epoch must fail closed");
            assert!(
                matches!(err, SdkError::StaleEpoch(_)),
                "expected StaleEpoch for ({lease},{policy},{cap}), got {err:?}"
            );
        }

        // Denied allow_list_dir fails closed.
        let mut no_list = MinimalListOnlyBroker::new("workspace", 5, 2, 3);
        no_list.allow_list_dir = false;
        let err = tool
            .execute(
                make_invocation_with_epochs(serde_json::json!({ "pattern": "**/*.rs" }), 5, 2, 3),
                make_ctx(Arc::new(no_list)),
            )
            .await
            .expect_err("allow_list_dir=false must fail closed");
        assert!(matches!(err, SdkError::CapabilityDenied(_)));

        // Denied allow_subdirectories fails closed when nested entries exist.
        let mut no_subdirs = MinimalListOnlyBroker::new("workspace", 5, 2, 3);
        no_subdirs.allow_subdirectories = false;
        let err = tool
            .execute(
                make_invocation_with_epochs(serde_json::json!({ "pattern": "**/*.rs" }), 5, 2, 3),
                make_ctx(Arc::new(no_subdirs)),
            )
            .await
            .expect_err("allow_subdirectories=false must fail closed on nested results");
        assert!(matches!(err, SdkError::CapabilityDenied(_)));

        // Restricted granted_capabilities on invocation fails closed.
        let mut restricted_inv =
            make_invocation_with_epochs(serde_json::json!({ "pattern": "**/*.rs" }), 5, 2, 3);
        restricted_inv.granted_capabilities = vec![CapabilitySpec::FsRead {
            root_handle: ResourceHandleId::new("workspace").unwrap(),
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: false,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        }];
        let err = tool
            .execute(restricted_inv, make_ctx(epoch_proxy.clone()))
            .await
            .expect_err("restricted granted_capabilities must fail closed");
        assert!(matches!(err, SdkError::CapabilityDenied(_)));

        // Matching epochs and grants succeed cleanly.
        let ok = tool
            .execute(
                make_invocation_with_epochs(serde_json::json!({ "pattern": "**/*.rs" }), 5, 2, 3),
                make_ctx(epoch_proxy.clone()),
            )
            .await
            .expect("authorized confined glob must succeed");
        assert_eq!(ok.details_json["entry_count"], 1);
        assert_eq!(ok.details_json["entries"][0]["path"], "sub/secret.rs");
    }
}

#[tokio::test]
async fn glob_brokered_normalizes_slashless_and_dot_slash_patterns_for_nested_matches() {
    let mut broker = MockGlobBroker::new("workspace", 5);
    broker.add_file("lib.rs", 10, Some(100));
    broker.add_file("src/top.rs", 20, Some(200));
    broker.add_file("src/nested/deep.rs", 30, Some(300));
    broker.add_file("README.md", 40, Some(400));
    let broker = Arc::new(broker);

    // 1. Slash-less single pattern `*.rs` expands to `**/*.rs` for broker matching so nested files
    //    are not dropped by `oms-security-runtime::fs_broker::search::glob_under_root`.
    let slashless = GlobTool::new()
        .execute(
            make_invocation(
                serde_json::json!({ "pattern": "*.rs", "file_type": "file" }),
                5,
            ),
            make_ctx(broker.clone()),
        )
        .await
        .expect("slash-less brokered glob must succeed");
    let found: Vec<&str> = slashless.details_json["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["path"].as_str().unwrap())
        .collect();
    assert_eq!(found, vec!["src/nested/deep.rs", "src/top.rs", "lib.rs"]);

    // 2. `./src/*.rs` strips `./` so broker matches `src/top.rs` (and not `src/nested/deep.rs`).
    let dot_slash = GlobTool::new()
        .execute(
            make_invocation(
                serde_json::json!({ "pattern": "./src/*.rs", "file_type": "file" }),
                5,
            ),
            make_ctx(broker.clone()),
        )
        .await
        .expect("./src/*.rs brokered glob must succeed");
    assert_eq!(dot_slash.details_json["entry_count"], 1);
    assert_eq!(dot_slash.details_json["entries"][0]["path"], "src/top.rs");

    let recorded = broker.recorded_patterns.lock().unwrap().clone();
    assert_eq!(recorded, vec!["**/*.rs", "src/*.rs"]);
}

#[tokio::test]
async fn glob_brokered_only_rejects_respect_gitignore_false_while_confined_root_honors_it() {
    let broker = Arc::new(MockGlobBroker::new("workspace", 5));

    // Brokered-only GlobTool fails closed on `respect_gitignore: false` rather than silently
    // ignoring it and falsely reporting `respect_gitignore: false`.
    let err = GlobTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "**/*.log",
                    "respect_gitignore": false
                }),
                5,
            ),
            make_ctx(broker),
        )
        .await
        .expect_err("brokered-only glob must reject respect_gitignore: false");
    assert!(matches!(err, SdkError::InvalidArgument(_)));

    // With a confined root registered in FallbackWhenUnsupported mode + a broker that does NOT
    // implement `fs_glob`, `respect_gitignore: false` falls back to the authorized confined walk
    // and finds ignored files.
    let dir = TempWorkspace::new("gitignore-fallback");
    fs::write(dir.path().join(".gitignore"), "*.log\n").unwrap();
    fs::write(dir.path().join("app.log"), "log\n").unwrap();
    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());
    let list_only_broker = Arc::new(MinimalListOnlyBroker::new("workspace", 5, 1, 1));
    let fallback_tool = GlobTool::new().with_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );

    let out = fallback_tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "*.log",
                    "respect_gitignore": false,
                    "file_type": "file"
                }),
                5,
            ),
            make_ctx(list_only_broker),
        )
        .await
        .expect("fallback confined-root glob must honor respect_gitignore: false when fs_glob is unsupported");
    assert_eq!(out.details_json["respect_gitignore"], false);
    assert_eq!(out.details_json["entry_count"], 1);
    assert_eq!(out.details_json["entries"][0]["path"], "app.log");

    // In Direct mode (`with_direct_confined_root`), `respect_gitignore: false` also succeeds
    // through the authorized confined walk.
    let direct_tool = GlobTool::new()
        .with_direct_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);
    let auth_broker = Arc::new(MockGlobBroker::new("workspace", 5));
    let direct_out = direct_tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "*.log",
                    "respect_gitignore": false,
                    "file_type": "file"
                }),
                5,
            ),
            make_ctx(auth_broker),
        )
        .await
        .expect("direct confined-root glob must honor respect_gitignore: false");
    assert_eq!(direct_out.details_json["respect_gitignore"], false);
    assert_eq!(direct_out.details_json["entry_count"], 1);
    assert_eq!(direct_out.details_json["entries"][0]["path"], "app.log");
}

/// Broker that allows `fs_list` while implementing and explicitly denying `fs_glob` by policy.
struct PolicyDenyingGlobBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    expected_policy: PolicyEpoch,
    expected_capability: CapabilityEpoch,
    fs_list_calls: AtomicU64,
}

impl PolicyDenyingGlobBroker {
    fn new(allowed_root: &str, lease: u64) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(lease),
            expected_policy: PolicyEpoch::initial(),
            expected_capability: CapabilityEpoch::initial(),
            fs_list_calls: AtomicU64::new(0),
        }
    }
}

#[async_trait]
impl HostCapProxy for PolicyDenyingGlobBroker {
    async fn fs_read(&self, _req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        Err(SdkError::CapabilityDenied("unused".into()))
    }

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        self.fs_list_calls.fetch_add(1, Ordering::Relaxed);
        if req.root_handle != self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease
            || req.policy_epoch != self.expected_policy
            || req.capability_epoch != self.expected_capability
        {
            return Err(SdkError::StaleEpoch("stale epoch".into()));
        }
        Ok(HostFsListResponse {
            entries: Vec::new(),
            truncated: false,
        })
    }

    async fn fs_glob(&self, _req: HostFsGlobRequest) -> Result<HostFsGlobResponse, SdkError> {
        Err(SdkError::CapabilityDenied(
            "fs_glob denied by host policy".into(),
        ))
    }
}

/// Broker without `fs_glob` that enforces per-directory `fs_list` outcomes (`Ok`,
/// `CapabilityDenied`, or `NotFound`) to verify nested directory authorization.
struct PathFilteredListBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    denied_dirs: Vec<String>,
    not_found_dirs: Vec<String>,
}

impl PathFilteredListBroker {
    fn new(allowed_root: &str, lease: u64) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(lease),
            denied_dirs: Vec::new(),
            not_found_dirs: Vec::new(),
        }
    }
}

#[async_trait]
impl HostCapProxy for PathFilteredListBroker {
    async fn fs_read(&self, _req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        Err(SdkError::CapabilityDenied("unused".into()))
    }

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        if req.root_handle != self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        let path = req.relative_path.as_str();
        if self.denied_dirs.iter().any(|denied| denied == path) {
            return Err(SdkError::CapabilityDenied(format!(
                "fs_list denied for `{path}`"
            )));
        }
        if self.not_found_dirs.iter().any(|missing| missing == path) {
            return Err(SdkError::NotFound(format!("directory `{path}` not found")));
        }
        Ok(HostFsListResponse {
            entries: Vec::new(),
            truncated: false,
        })
    }
}

#[tokio::test]
async fn glob_fallback_never_bypasses_broker_fs_glob_policy_denial_with_respect_gitignore_false() {
    let dir = TempWorkspace::new("glob-policy-denial");
    fs::write(dir.path().join("visible.rs"), "pub fn ok() {}\n").unwrap();
    fs::write(dir.path().join(".gitignore"), "*.log\n").unwrap();
    fs::write(dir.path().join("ignored.log"), "secret\n").unwrap();
    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());

    let fallback_tool =
        GlobTool::new().with_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);
    let denying_broker = Arc::new(PolicyDenyingGlobBroker::new("workspace", 5));

    // Passing `respect_gitignore: false` MUST still hit `HostCapProxy::fs_glob` and fail closed
    // with the broker's policy denial rather than falling back to local `SafeDir`.
    for args in [
        serde_json::json!({ "pattern": "**/*.rs" }),
        serde_json::json!({ "pattern": "**/*.log", "respect_gitignore": false }),
    ] {
        let err = fallback_tool
            .execute(
                make_invocation(args.clone(), 5),
                make_ctx(denying_broker.clone()),
            )
            .await
            .expect_err("FallbackWhenUnsupported must propagate broker fs_glob policy denial");
        assert!(
            matches!(err, SdkError::CapabilityDenied(ref msg) if msg.contains("fs_glob denied by host policy")),
            "expected broker policy denial for {args}, got {err:?}"
        );
    }
    assert_eq!(
        denying_broker.fs_list_calls.load(Ordering::Relaxed),
        0,
        "denied fs_glob must never fall through to local fs_list walk"
    );

    // Against an active broker that implements and allows `fs_glob`, `FallbackWhenUnsupported`
    // rejects `respect_gitignore: false` rather than bypassing the broker.
    let active_broker = Arc::new(MockGlobBroker::new("workspace", 5));
    let err = fallback_tool
        .execute(
            make_invocation(
                serde_json::json!({ "pattern": "**/*.log", "respect_gitignore": false }),
                5,
            ),
            make_ctx(active_broker),
        )
        .await
        .expect_err("FallbackWhenUnsupported must not bypass an active fs_glob broker");
    assert!(matches!(err, SdkError::InvalidArgument(_)));
}

#[tokio::test]
async fn glob_confined_local_eliminates_subdir_existence_oracle_and_verifies_siblings_depth_and_not_found()
 {
    let dir = TempWorkspace::new("glob-nested-auth");
    fs::create_dir_all(dir.path().join("sub")).unwrap();
    fs::create_dir_all(dir.path().join("a_public/deep")).unwrap();
    fs::create_dir_all(dir.path().join("b_private")).unwrap();
    fs::write(dir.path().join("top.rs"), "pub fn top() {}\n").unwrap();
    fs::write(dir.path().join("sub/exists.rs"), "pub fn exists() {}\n").unwrap();
    fs::write(dir.path().join("a_public/ok.rs"), "pub fn ok() {}\n").unwrap();
    fs::write(
        dir.path().join("a_public/deep/secret.rs"),
        "pub fn secret() {}\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("b_private/hidden.rs"),
        "pub fn hidden() {}\n",
    )
    .unwrap();
    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());

    let direct_tool = GlobTool::new().with_direct_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );
    let fallback_tool =
        GlobTool::new().with_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);

    for tool in [&direct_tool, &fallback_tool] {
        // 1. Subdirectory file-existence oracle blocked: BOTH existing and missing targets under
        //    an unauthorized subdirectory fail identically with `CapabilityDenied`.
        let mut no_subdirs = MinimalListOnlyBroker::new("workspace", 5, 1, 1);
        no_subdirs.allow_subdirectories = false;
        let no_subdirs = Arc::new(no_subdirs);
        for pattern in ["sub/exists.rs", "sub/missing.rs"] {
            let err = tool
                .execute(
                    make_invocation(serde_json::json!({ "pattern": pattern }), 5),
                    make_ctx(no_subdirs.clone()),
                )
                .await
                .expect_err("allow_subdirectories=false must fail closed regardless of match");
            assert!(
                matches!(err, SdkError::CapabilityDenied(_)),
                "expected CapabilityDenied for {pattern}, got {err:?}"
            );
        }

        // 2. Sibling directory authorization: allowing `a_public` MUST NOT skip checking
        //    sibling `b_private`.
        let mut deny_sibling = PathFilteredListBroker::new("workspace", 5);
        deny_sibling.denied_dirs.push("b_private".to_owned());
        let err = tool
            .execute(
                make_invocation(serde_json::json!({ "pattern": "**/*.rs" }), 5),
                make_ctx(Arc::new(deny_sibling)),
            )
            .await
            .expect_err("denied sibling directory must fail closed");
        assert!(matches!(err, SdkError::CapabilityDenied(_)));

        // 3. Depth >= 2 directory authorization: allowing shallow `a_public` MUST still verify
        //    `a_public/deep` for both existing and missing patterns.
        let mut deny_deep = PathFilteredListBroker::new("workspace", 5);
        deny_deep.denied_dirs.push("a_public/deep".to_owned());
        let deny_deep = Arc::new(deny_deep);
        for pattern in [
            "a_public/deep/secret.rs",
            "a_public/deep/missing.rs",
            "**/*.rs",
        ] {
            let err = tool
                .execute(
                    make_invocation(serde_json::json!({ "pattern": pattern }), 5),
                    make_ctx(deny_deep.clone()),
                )
                .await
                .expect_err("denied depth-2 directory must fail closed");
            assert!(
                matches!(err, SdkError::CapabilityDenied(_)),
                "expected CapabilityDenied for {pattern}, got {err:?}"
            );
        }

        // 4. `SdkError::NotFound` from broker `fs_list` on a subdirectory MUST fail closed
        //    rather than being treated as `Ok(())`.
        let mut not_found_sub = PathFilteredListBroker::new("workspace", 5);
        not_found_sub.not_found_dirs.push("sub".to_owned());
        let err = tool
            .execute(
                make_invocation(serde_json::json!({ "pattern": "sub/exists.rs" }), 5),
                make_ctx(Arc::new(not_found_sub)),
            )
            .await
            .expect_err("NotFound from broker fs_list must fail closed");
        assert!(matches!(err, SdkError::NotFound(_)));
    }
}

#[test]
fn glob_filter_rejects_double_bang_exclusion_inversion_and_supports_escaped_bang() {
    for bad in ["!!foo", "!!!foo", "!./!foo", "./!foo", "/!foo"] {
        let err = GlobFilterSet::parse(Some(bad), None, None)
            .expect_err("double or prefixed leading bang must fail closed");
        assert!(
            matches!(err, SdkError::InvalidArgument(_)),
            "expected InvalidArgument for {bad:?}, got {err:?}"
        );
    }
    let bad_exclude = vec!["!!foo".to_owned()];
    assert!(matches!(
        GlobFilterSet::parse(None, None, Some(&bad_exclude)),
        Err(SdkError::InvalidArgument(_))
    ));

    // Escaped literal `!` still works cleanly for both include and exclude.
    let literal_inc = GlobFilterSet::parse(Some(r"\!important.txt"), None, None).unwrap();
    assert!(literal_inc.matches("!important.txt"));
    assert!(!literal_inc.matches("other.txt"));

    let literal_exc = GlobFilterSet::parse(Some("*.txt;!\\!skip.txt"), None, None).unwrap();
    assert!(literal_exc.matches("keep.txt"));
    assert!(!literal_exc.matches("!skip.txt"));

    // `;` splits outside braces and character classes while literal commas stay intact.
    let parsed = GlobFilterSet::parse(Some("*.{rs,toml};foo,bar.txt"), None, None).unwrap();
    assert_eq!(parsed.includes, vec!["*.{rs,toml}", "foo,bar.txt"]);
    assert!(parsed.matches("src/lib.rs"));
    assert!(parsed.matches("Cargo.toml"));
    assert!(parsed.matches("foo,bar.txt"));
    assert!(!parsed.matches("foo"));
}

#[test]
fn glob_filter_honors_dir_only_and_anchored_exclusions_and_rejects_slash_only_patterns() {
    for bad in ["/", "//", "///", "./", "././", ".//", "!/", r"foo\/"] {
        let err = GlobFilterSet::parse(Some(bad), None, None)
            .expect_err("slash-only or dangling-escape inline pattern must fail closed");
        assert!(
            matches!(err, SdkError::InvalidArgument(_)),
            "expected InvalidArgument for inline {bad:?}, got {err:?}"
        );
        let extra = vec![bad.to_owned()];
        let excl_err = GlobFilterSet::parse(None, None, Some(&extra))
            .expect_err("slash-only or dangling-escape exclude pattern must fail closed");
        assert!(
            matches!(excl_err, SdkError::InvalidArgument(_)),
            "expected InvalidArgument for exclude {bad:?}, got {excl_err:?}"
        );
    }

    // Directory-only trailing slash preserves regular files while excluding directories and descendants.
    let dir_only = GlobFilterSet::parse(None, None, Some(&["foo/".to_owned()])).unwrap();
    assert!(dir_only.matches("foo"));
    assert!(dir_only.matches("sub/foo"));
    assert!(!dir_only.matches_entry("foo", true));
    assert!(!dir_only.matches_entry("sub/foo", true));
    assert!(!dir_only.matches("foo/bar.rs"));
    assert!(!dir_only.matches("sub/foo/bar.rs"));

    // Leading slash anchors the exclusion to the scan root.
    let anchored_dir = GlobFilterSet::parse(None, None, Some(&["/foo/".to_owned()])).unwrap();
    assert!(anchored_dir.matches("foo"));
    assert!(!anchored_dir.matches_entry("foo", true));
    assert!(!anchored_dir.matches("foo/bar.rs"));
    assert!(anchored_dir.matches_entry("sub/foo", true));
    assert!(anchored_dir.matches("sub/foo/bar.rs"));

    // Path-containing directory-only wildcard exclusion matches ancestor directory prefixes.
    let wildcard_dir = GlobFilterSet::parse(None, None, Some(&["a/*/foo/".to_owned()])).unwrap();
    assert!(wildcard_dir.matches("a/x/foo"));
    assert!(!wildcard_dir.matches_entry("a/x/foo", true));
    assert!(!wildcard_dir.matches("a/x/foo/leaf.rs"));
    assert!(wildcard_dir.matches_entry("b/x/foo", true));

    // `walk_exclude_patterns` normalizes repeated boundary slashes and redundant `./` prefixes.
    let normalized = GlobFilterSet::parse(
        None,
        None,
        Some(&["//foo//".to_owned(), "./bar/".to_owned()]),
    )
    .unwrap();
    assert_eq!(normalized.walk_exclude_patterns(), vec!["/foo/", "bar/"]);
}
