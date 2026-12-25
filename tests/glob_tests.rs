//! Integration tests for strictly brokered `glob` tool behavior.

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, AuthorizationBinding, BranchId, CapabilityEpoch, CapabilitySpec, ContentBlock,
    ContentDigest, FsConstraints, LeaseEpoch, LogicalCallId, PolicyEpoch, RelativeResourcePath,
    ResourceHandleId, SessionId, ToolInvocation, TurnId,
};
use oms_platform_fs_safe::glob_match;
use oms_sdk::{
    CancelSignal, EarlierSettled, HostCapProxy, HostFsEntryKind, HostFsGlobEntry,
    HostFsGlobRequest, HostFsGlobResponse, HostFsListRequest, HostFsListResponse,
    HostFsReadRequest, HostFsReadResponse, HostFsStatRequest, HostFsStatResponse, ProgressReporter,
    SdkError, Tool, ToolExecutionContext,
};
use oms_tool_files::{GlobFilterSet, GlobTool};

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
    broker_cap_override: Option<usize>,
    skipped_entries: u64,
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
            broker_cap_override: None,
            skipped_entries: 0,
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
            if !glob_match(&req.pattern, relative_to_anchor) {
                continue;
            }
            results.push(HostFsGlobEntry {
                relative_path: RelativeResourcePath::parse(path).unwrap(),
                kind: entry.kind,
                byte_size: entry.byte_size,
            });
        }
        let max = self
            .broker_cap_override
            .map_or(req.max_results as usize, |cap| {
                cap.min(req.max_results as usize)
            });
        let truncated = self.force_truncated || results.len() > max;
        results.truncate(max);
        Ok(HostFsGlobResponse {
            entries: results,
            truncated,
            skipped_entries: self.skipped_entries,
        })
    }
}

fn make_invocation_with_epochs(
    arguments_json: serde_json::Value,
    lease_epoch: u64,
    policy_epoch: u64,
    capability_epoch: u64,
) -> ToolInvocation {
    let granted_capabilities = GlobTool::new()
        .invocation_capabilities(&arguments_json)
        .unwrap_or_default();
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
        granted_capabilities,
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
async fn glob_fetches_full_broker_window_for_601_files_exclusions_and_preserves_broker_truncated() {
    let mut broker = MockGlobBroker::new("workspace", 5);
    for idx in 0..600_u64 {
        broker.add_file(&format!("f{idx:03}.rs"), 10, Some(1_000 + idx));
    }
    // Alphabetically last file is the newest!
    broker.add_file("z_newest.rs", 10, Some(999_999));
    let proxy = Arc::new(broker);

    // 1. Default max_results=200 must STILL rank `z_newest.rs` first across all 601 files.
    let ranked = GlobTool::new()
        .execute(
            make_invocation(serde_json::json!({ "pattern": "**/*.rs" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("601-file glob must succeed");
    assert_eq!(ranked.details_json["entry_count"], 200);
    assert_eq!(ranked.details_json["total_matched"], 601);
    assert_eq!(ranked.details_json["entries"][0]["path"], "z_newest.rs");
    assert_eq!(ranked.details_json["limit_reason"], "max_results");

    // 2. Exclusions (`exclude: ["f*"]`) must still discover `z_newest.rs` across 601 files.
    let excluded = GlobTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "**/*.rs",
                    "exclude": ["f*"]
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("601-file excluded glob must find z_newest.rs");
    assert_eq!(excluded.details_json["entry_count"], 1);
    assert_eq!(excluded.details_json["entries"][0]["path"], "z_newest.rs");
    assert_eq!(excluded.details_json["truncated"], false);

    // 3. When the broker itself truncates, `broker_truncated` MUST NOT be overwritten by
    //    `max_results` and the text must NOT fabricate a total matched count.
    let mut trunc_broker = MockGlobBroker::new("workspace", 5);
    for idx in 0..15_u64 {
        trunc_broker.add_file(&format!("f{idx:02}.rs"), 10, Some(100 + idx));
    }
    trunc_broker.broker_cap_override = Some(10);
    let trunc_proxy = Arc::new(trunc_broker);

    let partial = GlobTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "**/*.rs",
                    "max_results": 3
                }),
                5,
            ),
            make_ctx(trunc_proxy.clone()),
        )
        .await
        .expect("broker-truncated glob must succeed");
    assert_eq!(partial.details_json["truncated"], true);
    assert_eq!(partial.details_json["limit_reason"], "broker_truncated");
    assert!(!text_of(&partial).contains("Showing 3 of 10"));
    assert!(text_of(&partial).contains("truncated: broker_truncated"));

    // 4. When exclusions eliminate every entry from a truncated broker scan, warn explicitly.
    let empty_excluded = GlobTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "**/*.rs",
                    "exclude": ["f*"]
                }),
                5,
            ),
            make_ctx(trunc_proxy),
        )
        .await
        .expect("empty excluded truncated glob must succeed");
    assert_eq!(empty_excluded.details_json["entry_count"], 0);
    assert_eq!(empty_excluded.details_json["truncated"], true);
    assert_eq!(
        empty_excluded.details_json["limit_reason"],
        "broker_truncated"
    );
    assert!(text_of(&empty_excluded).contains("after exclusions"));
}

#[tokio::test]
async fn glob_filters_by_file_type_hidden_and_bang_exclusions() {
    let mut broker = MockGlobBroker::new("workspace", 5);
    broker.add_dir("src", Some(100));
    broker.add_file("src/lib.rs", 42, Some(200));
    broker.add_file("src/.hidden.rs", 12, Some(300));
    broker.add_file("target/debug/out.rs", 99, Some(400));
    let proxy = Arc::new(broker);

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

    let dirs_only = GlobTool::new()
        .execute(
            make_invocation(serde_json::json!({ "file_type": "dir" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect("file_type=dir glob must succeed");
    assert_eq!(dirs_only.details_json["entry_count"], 1);
    assert_eq!(text_of(&dirs_only), "src/");
}

#[tokio::test]
async fn glob_enforces_granted_capabilities_without_empty_bypass_and_propagates_errors() {
    let mut broker = MockGlobBroker::new("workspace", 5);
    broker.add_file("ok.rs", 5, Some(100));
    let proxy = Arc::new(broker);

    // 1. Empty `granted_capabilities` MUST fail closed (`CS-34`).
    let mut empty_grant = make_invocation(serde_json::json!({ "pattern": "**/*.rs" }), 5);
    empty_grant.granted_capabilities.clear();
    let err = GlobTool::new()
        .execute(empty_grant, make_ctx(proxy.clone()))
        .await
        .expect_err("empty granted_capabilities must fail closed");
    assert!(matches!(err, SdkError::CapabilityDenied(_)));

    // 2. Grant without `allow_list_dir` fails closed.
    let mut no_list_grant = make_invocation(serde_json::json!({ "pattern": "**/*.rs" }), 5);
    no_list_grant.granted_capabilities = vec![CapabilitySpec::FsRead {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        subpath: None,
        constraints: FsConstraints {
            max_read_bytes: None,
            allow_list_dir: false,
            allow_subdirectories: true,
            allowed_extensions: Vec::new(),
        },
    }];
    let err = GlobTool::new()
        .execute(no_list_grant, make_ctx(proxy.clone()))
        .await
        .expect_err("grant without allow_list_dir must fail closed");
    assert!(matches!(err, SdkError::CapabilityDenied(_)));

    // 3. Stale lease epoch fails closed.
    let stale_err = GlobTool::new()
        .execute(
            make_invocation(serde_json::json!({ "pattern": "**/*.rs" }), 99),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("stale lease epoch must fail closed");
    assert!(matches!(stale_err, SdkError::StaleEpoch(_)));

    // 4. Invalid inputs fail closed (including removed `respect_gitignore`).
    for bad_args in [
        serde_json::json!({ "path": "../outside" }),
        serde_json::json!({ "max_results": 0 }),
        serde_json::json!({ "pattern": "[unclosed" }),
        serde_json::json!({ "pattern": "!" }),
        serde_json::json!({ "respect_gitignore": false }),
    ] {
        let err = GlobTool::new()
            .execute(
                make_invocation(bad_args.clone(), 5),
                make_ctx(proxy.clone()),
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
async fn glob_is_refused_under_a_grant_for_some_extensions_only() {
    let mut broker = MockGlobBroker::new("workspace", 5);
    broker.add_file("b.key", 5, Some(200));
    let mut invocation = make_invocation(serde_json::json!({}), 5);
    invocation.granted_capabilities = vec![CapabilitySpec::FsRead {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        subpath: None,
        constraints: FsConstraints {
            max_read_bytes: None,
            allow_list_dir: true,
            allow_subdirectories: true,
            allowed_extensions: vec![".rs".to_owned()],
        },
    }];
    let refused = GlobTool::new()
        .execute(invocation, make_ctx(Arc::new(broker)))
        .await;
    assert!(
        matches!(refused, Err(SdkError::CapabilityDenied(_))),
        "{refused:?}"
    );
}

#[tokio::test]
async fn glob_brokered_normalizes_slashless_and_dot_slash_patterns_for_nested_matches() {
    let mut broker = MockGlobBroker::new("workspace", 5);
    broker.add_file("lib.rs", 10, Some(100));
    broker.add_file("src/top.rs", 20, Some(200));
    broker.add_file("src/nested/deep.rs", 30, Some(300));
    broker.add_file("README.md", 40, Some(400));
    let broker = Arc::new(broker);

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

    let literal_inc = GlobFilterSet::parse(Some(r"\!important.txt"), None, None).unwrap();
    assert!(literal_inc.matches("!important.txt"));
    assert!(!literal_inc.matches("other.txt"));

    let literal_exc = GlobFilterSet::parse(Some("*.txt;!\\!skip.txt"), None, None).unwrap();
    assert!(literal_exc.matches("keep.txt"));
    assert!(!literal_exc.matches("!skip.txt"));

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

#[tokio::test]
async fn glob_brokered_falls_back_to_wildcard_when_prefix_expansion_exceeds_walk_limits() {
    // 2048 x 2-byte UTF-8 char = 4096 bytes (at `MAX_GLOB_PATTERN_BYTES`): valid on its own,
    // but prefixing `"**/"` would produce 4099 bytes (> 4096). `broker_grep_path_glob()` /
    // `broker_glob_pattern()` must fall back to `"**/*"` instead of passing an oversized pattern
    // to the broker, while local post-filtering still matches the exact file name.
    let near_limit_name = "é".repeat(2048);
    assert_eq!(near_limit_name.len(), 4096);

    let mut broker = MockGlobBroker::new("workspace", 5);
    broker.add_file(&near_limit_name, 12, Some(1000));
    broker.add_file("other.txt", 5, Some(900));
    let broker = Arc::new(broker);

    let out = GlobTool::new()
        .execute(
            make_invocation(
                serde_json::json!({ "pattern": near_limit_name, "file_type": "file" }),
                5,
            ),
            make_ctx(broker.clone()),
        )
        .await
        .expect("near-limit slashless pattern must fall back to wildcard broker query");

    let recorded = broker.recorded_patterns.lock().unwrap().clone();
    assert_eq!(recorded, vec!["**/*"]);
    assert_eq!(out.details_json["entry_count"], 1);
    assert_eq!(out.details_json["entries"][0]["path"], near_limit_name);
}

#[tokio::test]
async fn glob_surfaces_broker_skipped_entries_in_text_and_details() {
    let mut broker = MockGlobBroker::new("workspace", 5);
    broker.add_file("src/visible.rs", 10, Some(100));
    broker.skipped_entries = 3;
    let proxy = Arc::new(broker);

    let non_empty = GlobTool::new()
        .execute(
            make_invocation(serde_json::json!({ "pattern": "**/*.rs" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("glob with skipped entries must succeed");
    assert_eq!(non_empty.details_json["skipped_entries"], 3);
    assert!(
        text_of(&non_empty).contains("3 workspace entries could not be read or were skipped"),
        "non-empty glob must report skipped_entries: {}",
        text_of(&non_empty)
    );

    let empty = GlobTool::new()
        .execute(
            make_invocation(serde_json::json!({ "pattern": "**/*.py" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect("empty glob with skipped entries must succeed");
    assert_eq!(empty.details_json["entry_count"], 0);
    assert_eq!(empty.details_json["skipped_entries"], 3);
    assert!(
        text_of(&empty).contains("3 workspace entries could not be read or were skipped"),
        "empty glob must report skipped_entries: {}",
        text_of(&empty)
    );
}
