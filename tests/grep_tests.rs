//! Integration tests for brokered and confined-local `grep` tool behavior.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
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
use oms_platform_fs_safe::{FsSafeError, SafeDir};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, HostCapProxy, HostFsGrepMatch,
    HostFsGrepRequest, HostFsGrepResponse, HostFsListRequest, HostFsListResponse,
    HostFsReadRequest, HostFsReadResponse, ProgressReporter, SdkError, Tool, ToolExecutionContext,
};
use oms_tool_files::{
    GrepProvenanceRecord, GrepTool, MAX_GREP_LINE_BYTES, MAX_GREP_OUTPUT_BYTES,
    MAX_GREP_TOTAL_FILE_TEXT_BYTES, compute_hashline_tag, format_hashline_line,
};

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
            "oms-tool-files-grep-{label}-{}-{nanos}-{id}",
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

struct MockGrepBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    expected_policy: PolicyEpoch,
    expected_capability: CapabilityEpoch,
    files: BTreeMap<String, String>,
    support_fs_grep: bool,
    truncate_lines_to: Option<usize>,
    total_read_bytes: AtomicU64,
}

impl MockGrepBroker {
    fn new(allowed_root: &str, expected_lease: u64) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(expected_lease),
            expected_policy: PolicyEpoch::initial(),
            expected_capability: CapabilityEpoch::initial(),
            files: BTreeMap::new(),
            support_fs_grep: true,
            truncate_lines_to: Some(MAX_GREP_LINE_BYTES),
            total_read_bytes: AtomicU64::new(0),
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

    fn insert(&mut self, path: &str, content: &str) {
        self.files.insert(path.to_owned(), content.to_owned());
    }
}

#[async_trait]
impl HostCapProxy for MockGrepBroker {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        self.validate(
            &req.root_handle,
            req.lease_epoch,
            req.policy_epoch,
            req.capability_epoch,
        )?;
        let Some(text) = self.files.get(req.relative_path.as_str()) else {
            return Err(SdkError::NotFound(req.relative_path.as_str().to_owned()));
        };
        let bytes = text.as_bytes();
        let start = usize::try_from(req.offset)
            .unwrap_or(bytes.len())
            .min(bytes.len());
        let end = start
            .saturating_add(req.max_bytes as usize)
            .min(bytes.len());
        let slice = &bytes[start..end];
        self.total_read_bytes
            .fetch_add(slice.len() as u64, Ordering::Relaxed);
        Ok(HostFsReadResponse {
            content: slice.to_vec(),
            eof: end == bytes.len(),
            total_size: bytes.len() as u64,
        })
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

    async fn fs_grep(&self, req: HostFsGrepRequest) -> Result<HostFsGrepResponse, SdkError> {
        if !self.support_fs_grep {
            return Err(SdkError::CapabilityDenied(
                "fs_grep is not supported by this HostCapProxy".into(),
            ));
        }
        self.validate(
            &req.root_handle,
            req.lease_epoch,
            req.policy_epoch,
            req.capability_epoch,
        )?;

        let scope = req.relative_path.as_str();
        let source = if req.regex {
            req.pattern.clone()
        } else {
            regex::escape(&req.pattern)
        };
        let compiled = regex::RegexBuilder::new(&source)
            .case_insensitive(req.case_insensitive)
            .build()
            .map_err(|err| SdkError::InvalidArgument(err.to_string()))?;

        let mut matches = Vec::new();
        let mut scanned = 0_u64;
        for (path, text) in &self.files {
            if !scope.is_empty() && path != scope && !path.starts_with(&format!("{scope}/")) {
                continue;
            }
            scanned = scanned.saturating_add(1);
            for (idx, line) in text.lines().enumerate() {
                if let Some(found) = compiled.find(line) {
                    let line_text = match self.truncate_lines_to {
                        Some(limit) if line.len() > limit => {
                            let mut cut = limit;
                            while cut > 0 && !line.is_char_boundary(cut) {
                                cut -= 1;
                            }
                            line.get(..cut).unwrap_or_default().to_owned()
                        }
                        _ => line.to_owned(),
                    };
                    matches.push(HostFsGrepMatch {
                        relative_path: RelativeResourcePath::parse(path).unwrap(),
                        line_number: (idx + 1) as u64,
                        column: u32::try_from(found.start()).ok(),
                        line_text,
                    });
                }
            }
        }
        let max = req.max_matches as usize;
        let truncated = matches.len() > max;
        matches.truncate(max);
        Ok(HostFsGrepResponse {
            matches,
            truncated,
            files_scanned: scanned,
        })
    }
}

/// Real `SafeDir`-backed `HostCapProxy` that inherits default `fs_grep` ("`fs_grep` is not
/// supported") while enforcing all three fencing epochs, `root_handle`, and `fs_read`/`fs_list`
/// grants against the real temporary workspace.
struct SafeDirMinimalBroker {
    allowed_root: ResourceHandleId,
    safe_dir: Arc<SafeDir>,
    expected_lease: LeaseEpoch,
    expected_policy: PolicyEpoch,
    expected_capability: CapabilityEpoch,
    allow_fs_read: bool,
}

impl SafeDirMinimalBroker {
    fn new(
        allowed_root: &str,
        safe_dir: Arc<SafeDir>,
        lease: u64,
        policy: u64,
        capability: u64,
    ) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            safe_dir,
            expected_lease: LeaseEpoch::new(lease),
            expected_policy: PolicyEpoch::new(policy),
            expected_capability: CapabilityEpoch::new(capability),
            allow_fs_read: true,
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
}

fn map_safe_err(err: FsSafeError) -> SdkError {
    match err {
        FsSafeError::SymlinkBlocked { .. }
        | FsSafeError::PathEscape { .. }
        | FsSafeError::PathTraversal { .. }
        | FsSafeError::AbsolutePathNotAllowed { .. }
        | FsSafeError::PermissionDenied { .. }
        | FsSafeError::ReservedMetadataPath { .. } => SdkError::CapabilityDenied(err.to_string()),
        FsSafeError::NotFound { .. } => SdkError::NotFound(err.to_string()),
        FsSafeError::InvalidPath { .. }
        | FsSafeError::NotARegularFile { .. }
        | FsSafeError::NotADirectory { .. } => SdkError::InvalidArgument(err.to_string()),
        other => SdkError::Internal(other.to_string()),
    }
}

#[async_trait]
impl HostCapProxy for SafeDirMinimalBroker {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        self.validate(
            &req.root_handle,
            req.lease_epoch,
            req.policy_epoch,
            req.capability_epoch,
        )?;
        if !self.allow_fs_read {
            return Err(SdkError::CapabilityDenied("fs_read denied".into()));
        }
        let bounded = self
            .safe_dir
            .read_file_bounded(req.relative_path.as_str(), req.max_bytes as usize)
            .map_err(map_safe_err)?;
        Ok(HostFsReadResponse {
            content: bounded.bytes,
            eof: !bounded.truncated,
            total_size: bounded.total_size_bytes,
        })
    }

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        self.validate(
            &req.root_handle,
            req.lease_epoch,
            req.policy_epoch,
            req.capability_epoch,
        )?;
        let listing = self
            .safe_dir
            .list_dir_page_bounded(req.relative_path.as_str(), req.max_entries as usize)
            .map_err(map_safe_err)?;
        Ok(HostFsListResponse {
            entries: listing
                .entries
                .into_iter()
                .map(|entry| oms_sdk::HostFsDirEntry {
                    name: entry.name,
                    is_dir: entry.kind == oms_platform_fs_safe::EntryKind::Directory,
                    byte_size: entry.size_bytes.unwrap_or(0),
                })
                .collect(),
            truncated: listing.truncated,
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
        tool_id: "grep".to_owned(),
        arguments_json,
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: Some(AuthorizationBinding {
            module_digest: ArtifactDigest::sha256_of(b"oms-tool-files"),
            tool_id: "grep".to_owned(),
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
async fn grep_searches_brokered_matches_with_regex_hashline_and_context_lines() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    let source = "fn before() {}\nlet token_alpha = 1;\nfn middle() {}\nlet token_beta = 2;\nfn after() {}\n";
    broker.insert("src/engine.rs", source);
    let proxy = Arc::new(broker);

    let out = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "token_(alpha|beta)",
                    "context_lines": 1
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("brokered grep must succeed");

    let text = text_of(&out);
    let expected_tag = compute_hashline_tag(source);
    assert!(text.starts_with(&format!("[src/engine.rs#{expected_tag}]")));
    assert!(text.contains(&format_hashline_line(1, "fn before() {}")));
    assert!(text.contains(&format_hashline_line(2, "let token_alpha = 1;")));
    assert!(text.contains(&format_hashline_line(3, "fn middle() {}")));
    assert!(text.contains(&format_hashline_line(4, "let token_beta = 2;")));
    assert!(text.contains(&format_hashline_line(5, "fn after() {}")));
    assert_eq!(out.details_json["match_count"], 2);
    assert_eq!(out.details_json["context_lines"], 1);
    assert_eq!(out.details_json["hashline"], true);

    // Non-hashline mode uses `N:` for matches and `N-` for context lines.
    let plain = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "token_alpha",
                    "context_lines": 1,
                    "hashline": false
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("non-hashline grep must succeed");
    let plain_text = text_of(&plain);
    assert!(plain_text.contains("1-fn before() {}"));
    assert!(plain_text.contains("2:let token_alpha = 1;"));
    assert!(plain_text.contains("3-fn middle() {}"));
}

#[tokio::test]
async fn grep_applies_glob_includes_and_bang_exclusions() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    broker.insert("src/keep.rs", "let needle = 1;\n");
    broker.insert("src/skip.txt", "let needle = 2;\n");
    broker.insert("generated/auto.rs", "let needle = 3;\n");
    broker.insert("target/debug/out.rs", "let needle = 4;\n");
    let proxy = Arc::new(broker);

    let out = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "needle",
                    "glob": "*.rs;!generated/**",
                    "exclude": ["!target"]
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("glob + exclusion grep must succeed");

    assert_eq!(out.details_json["match_count"], 1);
    assert_eq!(out.details_json["matches"][0]["path"], "src/keep.rs");
}

#[tokio::test]
async fn grep_filters_matches_and_context_by_inline_line_range_selectors() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    broker.insert(
        "src/lib.rs",
        "hit 1\nhit 2\nhit 3\nhit 4\nhit 5\nhit 6\nhit 7\nhit 8\n",
    );
    let proxy = Arc::new(broker);

    let out = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "hit",
                    "path": "src/lib.rs:2-3,7-8"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("line-range grep must succeed");

    let matched_lines: Vec<u64> = out.details_json["matches"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["line_number"].as_u64().unwrap())
        .collect();
    assert_eq!(matched_lines, vec![2, 3, 7, 8]);
    assert!(text_of(&out).contains("..."));

    // Display-only selectors (`:raw`, `:conflicts`, `:-3`) are rejected on grep.
    for invalid in ["src/lib.rs:raw", "src/lib.rs:conflicts", "src/lib.rs:-3"] {
        let err = GrepTool::new()
            .execute(
                make_invocation(serde_json::json!({ "pattern": "hit", "path": invalid }), 5),
                make_ctx(proxy.clone()),
            )
            .await
            .expect_err("non-range selector must be rejected by grep");
        assert!(matches!(err, SdkError::InvalidArgument(_)));
    }
}

#[tokio::test]
async fn grep_enforces_per_file_match_cap_and_offset_limit_pagination() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    broker.insert("a.rs", "x1\nx2\nx3\nx4\nx5\n");
    broker.insert("b.rs", "x1\nx2\nx3\nx4\n");
    let proxy = Arc::new(broker);

    // Per-file cap = 2 -> a.rs yields 2, b.rs yields 2 (4 capped total).
    // Page 1: offset 0, limit 3 -> 3 matches, next_offset = 3.
    let page_one = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "x\\d",
                    "max_matches_per_file": 2,
                    "offset": 0,
                    "limit": 3
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("page 1 must succeed");

    assert_eq!(page_one.details_json["match_count"], 3);
    assert_eq!(page_one.details_json["total_matches"], 4);
    assert_eq!(page_one.details_json["has_more"], true);
    assert_eq!(page_one.details_json["next_offset"], 3);
    assert_eq!(page_one.details_json["truncated"], true);
    assert_eq!(
        page_one.details_json["capped_files"],
        serde_json::json!(["a.rs", "b.rs"])
    );

    // Page 2: offset 3, limit 3 -> final 1 match, has_more = false.
    let page_two = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "x\\d",
                    "max_matches_per_file": 2,
                    "offset": 3,
                    "limit": 3
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("page 2 must succeed");

    assert_eq!(page_two.details_json["match_count"], 1);
    assert_eq!(page_two.details_json["has_more"], false);
    assert_eq!(page_two.details_json["matches"][0]["path"], "b.rs");
    assert_eq!(page_two.details_json["matches"][0]["line_number"], 2);

    // Offset past end returns clean empty page.
    let past_end = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "x\\d",
                    "max_matches_per_file": 2,
                    "offset": 10,
                    "limit": 3
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("offset past end must succeed cleanly");
    assert_eq!(past_end.details_json["match_count"], 0);
    assert!(text_of(&past_end).contains("No more matches"));
}

#[tokio::test]
async fn grep_invokes_provenance_recorder_and_read_observer_for_seen_lines() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    let source = "l1\nl2\nmatch_here\nl4\nl5\n";
    broker.insert("src/prov.rs", source);
    let proxy = Arc::new(broker);

    let records = Arc::new(Mutex::new(Vec::<GrepProvenanceRecord>::new()));
    let rec_clone = Arc::clone(&records);
    let observed = Arc::new(Mutex::new(Vec::<(String, Option<Vec<u32>>)>::new()));
    let obs_clone = Arc::clone(&observed);

    let tool = GrepTool::new()
        .with_provenance_recorder(Arc::new(move |record| {
            rec_clone.lock().unwrap().push(record.clone());
        }))
        .with_read_observer(Arc::new(move |path, _text, lines| {
            obs_clone
                .lock()
                .unwrap()
                .push((path.to_owned(), lines.map(<[u32]>::to_vec)));
        }));

    tool.execute(
        make_invocation(
            serde_json::json!({
                "pattern": "match_here",
                "context_lines": 1
            }),
            5,
        ),
        make_ctx(proxy),
    )
    .await
    .expect("grep with provenance recorder must succeed");

    let recs = records.lock().unwrap();
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].root_handle.as_str(), "workspace");
    assert_eq!(recs[0].relative_path.as_str(), "src/prov.rs");
    assert_eq!(recs[0].file_text.as_deref(), Some(source));
    assert_eq!(
        recs[0].file_hash.as_deref(),
        Some(compute_hashline_tag(source).as_str())
    );
    assert_eq!(recs[0].seen_lines, vec![2, 3, 4]);

    let obs = observed.lock().unwrap();
    assert_eq!(obs.len(), 1);
    assert_eq!(obs[0].0, "src/prov.rs");
    assert_eq!(obs[0].1, Some(vec![2, 3, 4]));
}

#[tokio::test]
async fn grep_local_confined_fallback_honors_gitignore_and_emits_zero_hit_hint() {
    let dir = TempWorkspace::new("gitignore");
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::create_dir_all(dir.path().join("ignored")).unwrap();
    fs::write(dir.path().join(".gitignore"), "ignored/\n").unwrap();
    fs::write(dir.path().join("src/main.rs"), "fn main() {}\n").unwrap();
    fs::write(
        dir.path().join("ignored/secret_note.txt"),
        "special_ignored_token\n",
    )
    .unwrap();

    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());
    let proxy = Arc::new(SafeDirMinimalBroker::new(
        "workspace",
        Arc::clone(&safe_dir),
        5,
        1,
        1,
    ));
    let tool =
        GrepTool::new().with_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);

    // 1. Default `respect_gitignore: true` finds 0 matches and surfaces fallback hint.
    let zero_out = tool
        .execute(
            make_invocation(serde_json::json!({ "pattern": "special_ignored_token" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("confined local grep must succeed");

    assert_eq!(zero_out.details_json["match_count"], 0);
    let hint = zero_out.details_json["gitignore_fallback_hint"]
        .as_str()
        .expect("gitignore fallback hint must be present");
    assert!(hint.contains("ignored/secret_note.txt"));
    assert!(hint.contains("respect_gitignore: false"));
    assert!(text_of(&zero_out).contains("respect_gitignore: false"));

    // 2. Passing `respect_gitignore: false` locates the gitignored match.
    let found_out = tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "special_ignored_token",
                    "respect_gitignore": false
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("respect_gitignore: false grep must find ignored file");
    assert_eq!(found_out.details_json["match_count"], 1);
    assert_eq!(
        found_out.details_json["matches"][0]["path"],
        "ignored/secret_note.txt"
    );
}

#[tokio::test]
async fn grep_propagates_broker_security_denials_without_falling_back_to_local_dir() {
    let dir = TempWorkspace::new("security");
    fs::write(dir.path().join("visible.txt"), "secret_token\n").unwrap();
    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());

    let broker = Arc::new(MockGrepBroker::new("workspace", 5));
    let tool =
        GrepTool::new().with_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);

    // Stale lease epoch MUST fail closed even though a confined SafeDir is registered.
    let stale_err = tool
        .execute(
            make_invocation(serde_json::json!({ "pattern": "secret_token" }), 999),
            make_ctx(broker.clone()),
        )
        .await
        .expect_err("stale epoch must fail closed");
    assert!(matches!(stale_err, SdkError::StaleEpoch(_)));

    // Unauthorized root MUST fail closed.
    let unauth_err = tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "root_handle": "other-root",
                    "pattern": "secret_token"
                }),
                5,
            ),
            make_ctx(broker),
        )
        .await
        .expect_err("unauthorized root must fail closed");
    assert!(matches!(unauth_err, SdkError::CapabilityDenied(_)));
}

#[cfg(unix)]
#[tokio::test]
async fn grep_confined_local_never_follows_escaping_symlinks() {
    let allowed = TempWorkspace::new("allowed-sym");
    let secret = TempWorkspace::new("secret-sym");
    fs::write(secret.path().join("creds.txt"), "TOP_SECRET_GREP_TOKEN\n").unwrap();
    fs::write(allowed.path().join("safe.txt"), "ordinary line\n").unwrap();
    std::os::unix::fs::symlink(secret.path(), allowed.path().join("escape_dir")).unwrap();
    std::os::unix::fs::symlink(
        secret.path().join("creds.txt"),
        allowed.path().join("escape_file.txt"),
    )
    .unwrap();

    let safe_dir = Arc::new(SafeDir::open(allowed.path()).unwrap());
    let tool = GrepTool::new().with_direct_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );
    let proxy = Arc::new(SafeDirMinimalBroker::new("workspace", safe_dir, 1, 1, 1));

    let out = tool
        .execute(
            make_invocation(serde_json::json!({ "pattern": "TOP_SECRET_GREP_TOKEN" }), 1),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("confined walk must complete without following symlinks");
    assert_eq!(out.details_json["match_count"], 0);

    // Direct targeting of the symlink must be denied fail-closed.
    let err = tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "TOP_SECRET_GREP_TOKEN",
                    "path": "escape_dir/creds.txt"
                }),
                1,
            ),
            make_ctx(proxy),
        )
        .await
        .expect_err("traversing symlink in grep path must fail closed");
    assert!(matches!(err, SdkError::CapabilityDenied(_)));
}

#[tokio::test]
async fn grep_direct_and_fallback_confined_roots_fail_closed_without_broker_authorization() {
    let dir = TempWorkspace::new("grep-auth-fence");
    fs::write(dir.path().join("secret.rs"), "const TOKEN: u32 = 42;\n").unwrap();
    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());

    let direct_tool = GrepTool::new().with_direct_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );
    let fallback_tool = GrepTool::new().with_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );

    // 1. Direct confined root MUST fail closed against DenyAllHostCapProxy.
    let deny_proxy = Arc::new(DenyAllHostCapProxy::new("denied"));
    let denied = direct_tool
        .execute(
            make_invocation_with_epochs(serde_json::json!({ "pattern": "TOKEN" }), 5, 2, 3),
            make_ctx(deny_proxy),
        )
        .await
        .expect_err("direct confined grep must fail closed against DenyAllHostCapProxy");
    assert!(matches!(denied, SdkError::CapabilityDenied(_)));

    // 2. Both Direct and FallbackWhenUnsupported MUST validate all three fencing epochs and
    //    fs_read authority via `ctx.host_caps` even when default `fs_grep` returns unsupported.
    let broker = Arc::new(SafeDirMinimalBroker::new(
        "workspace",
        Arc::clone(&safe_dir),
        5,
        2,
        3,
    ));
    for tool in [&direct_tool, &fallback_tool] {
        for (lease, policy, cap) in [(4, 2, 3), (5, 1, 3), (5, 2, 2)] {
            let err = tool
                .execute(
                    make_invocation_with_epochs(
                        serde_json::json!({ "pattern": "TOKEN" }),
                        lease,
                        policy,
                        cap,
                    ),
                    make_ctx(broker.clone()),
                )
                .await
                .expect_err("stale fencing epoch must fail closed");
            assert!(
                matches!(err, SdkError::StaleEpoch(_)),
                "expected StaleEpoch for ({lease},{policy},{cap}), got {err:?}"
            );
        }

        // Single-file target with stale epoch also fails closed.
        let file_stale = tool
            .execute(
                make_invocation_with_epochs(
                    serde_json::json!({ "path": "secret.rs", "pattern": "TOKEN" }),
                    4,
                    2,
                    3,
                ),
                make_ctx(broker.clone()),
            )
            .await
            .expect_err("single-file stale epoch must fail closed");
        assert!(matches!(file_stale, SdkError::StaleEpoch(_)));

        // List-only broker that denies `fs_read` fails closed.
        let mut no_read = SafeDirMinimalBroker::new("workspace", Arc::clone(&safe_dir), 5, 2, 3);
        no_read.allow_fs_read = false;
        let err = tool
            .execute(
                make_invocation_with_epochs(serde_json::json!({ "pattern": "TOKEN" }), 5, 2, 3),
                make_ctx(Arc::new(no_read)),
            )
            .await
            .expect_err("fs_read denial must fail closed");
        assert!(matches!(err, SdkError::CapabilityDenied(_)));

        // Restricted granted_capabilities on invocation fails closed.
        let mut restricted =
            make_invocation_with_epochs(serde_json::json!({ "pattern": "TOKEN" }), 5, 2, 3);
        restricted.granted_capabilities = vec![CapabilitySpec::FsRead {
            root_handle: ResourceHandleId::new("workspace").unwrap(),
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes: Some(1024),
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: vec![".md".to_owned()],
            },
        }];
        let err = tool
            .execute(restricted, make_ctx(broker.clone()))
            .await
            .expect_err("extension-restricted grant must fail closed for grep");
        assert!(matches!(err, SdkError::CapabilityDenied(_)));

        // Matching epochs and grants succeed cleanly (both directory and single file).
        let ok = tool
            .execute(
                make_invocation_with_epochs(
                    serde_json::json!({ "path": "secret.rs", "pattern": "TOKEN" }),
                    5,
                    2,
                    3,
                ),
                make_ctx(broker.clone()),
            )
            .await
            .expect("authorized confined single-file grep must succeed");
        assert_eq!(ok.details_json["match_count"], 1);
    }
}

#[tokio::test]
async fn grep_preserves_broker_matches_past_truncated_line_column_boundary() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    let prefix = "a".repeat(3_000);
    let long_line = format!("{prefix}DEEP_NEEDLE_TAIL\n");
    broker.insert("minified.js", &long_line);
    let proxy = Arc::new(broker);

    // Broker truncates `line_text` to 2,048 bytes (matching `oms-security-runtime`), so
    // `DEEP_NEEDLE_TAIL` is no longer present in `hit.line_text`. `GrepTool` must keep the match.
    let out = GrepTool::new()
        .execute(
            make_invocation(serde_json::json!({ "pattern": "DEEP_NEEDLE_TAIL" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect("brokered grep past column 2048 must succeed");

    assert_eq!(out.details_json["match_count"], 1);
    assert_eq!(out.details_json["matches"][0]["path"], "minified.js");
    assert_eq!(out.details_json["matches"][0]["line_number"], 1);
    assert_eq!(out.details_json["matches"][0]["column"], 3_000);
    assert_eq!(
        out.details_json["matches"][0]["line_text"]
            .as_str()
            .unwrap()
            .len(),
        MAX_GREP_LINE_BYTES
    );
}

#[tokio::test]
async fn grep_brokered_only_rejects_unsupported_flags_and_gives_truthful_gitignore_hint() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    broker.insert(".gitignore", "ignored/\n");
    broker.insert("src/main.rs", "fn main() {}\n");
    let proxy = Arc::new(broker);

    // 1. Strictly brokered mode fails closed on `respect_gitignore: false` and `include_hidden: true`.
    for unsupported_args in [
        serde_json::json!({ "pattern": "x", "respect_gitignore": false }),
        serde_json::json!({ "pattern": "x", "include_hidden": true }),
    ] {
        let err = GrepTool::new()
            .execute(
                make_invocation(unsupported_args.clone(), 5),
                make_ctx(proxy.clone()),
            )
            .await
            .expect_err("brokered-only grep must reject unsupported flags");
        assert!(
            matches!(err, SdkError::InvalidArgument(_)),
            "expected InvalidArgument for {unsupported_args}, got {err:?}"
        );
    }

    // 2. Zero-hit brokered gitignore hint MUST NOT advise passing `respect_gitignore: false`.
    let zero_hit = GrepTool::new()
        .execute(
            make_invocation(serde_json::json!({ "pattern": "absent_token" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect("brokered zero-hit grep must succeed");
    let hint = zero_hit.details_json["gitignore_fallback_hint"]
        .as_str()
        .expect("brokered .gitignore note must be present");
    assert!(
        !hint.contains("respect_gitignore: false"),
        "brokered hint must not advise unsupported respect_gitignore: false; got: {hint}"
    );
    assert_eq!(zero_hit.details_json["respect_gitignore"], true);
    assert_eq!(zero_hit.details_json["include_hidden"], false);

    // 3. Confined-root mode genuinely honors `include_hidden: true` and reports it truthfully.
    let dir = TempWorkspace::new("hidden-grep");
    fs::write(dir.path().join(".env"), "API_MARKER=present\n").unwrap();
    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());
    let local_broker = Arc::new(SafeDirMinimalBroker::new(
        "workspace",
        Arc::clone(&safe_dir),
        5,
        1,
        1,
    ));
    let tool =
        GrepTool::new().with_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);
    let hidden_out = tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "API_MARKER",
                    "include_hidden": true
                }),
                5,
            ),
            make_ctx(local_broker),
        )
        .await
        .expect("confined-root grep with include_hidden: true must succeed");
    assert_eq!(hidden_out.details_json["include_hidden"], true);
    assert_eq!(hidden_out.details_json["match_count"], 1);
    assert_eq!(hidden_out.details_json["matches"][0]["path"], ".env");
}

#[tokio::test]
async fn grep_bounds_minified_lines_total_output_bytes_and_cumulative_file_loads() {
    // 1. Confined local grep truncates minified lines to `MAX_GREP_LINE_BYTES` while preserving
    //    exact match column past 2,048 bytes.
    let dir = TempWorkspace::new("minified-bounds");
    let huge_line = format!(
        "{}MINIFIED_NEEDLE{}\n",
        "x".repeat(50_000),
        "y".repeat(50_000)
    );
    fs::write(dir.path().join("bundle.min.js"), &huge_line).unwrap();
    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());
    let local_broker = Arc::new(SafeDirMinimalBroker::new(
        "workspace",
        Arc::clone(&safe_dir),
        5,
        1,
        1,
    ));
    let local_tool = GrepTool::new()
        .with_direct_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);

    let min_out = local_tool
        .execute(
            make_invocation(serde_json::json!({ "pattern": "MINIFIED_NEEDLE" }), 5),
            make_ctx(local_broker),
        )
        .await
        .expect("minified line grep must succeed");
    assert_eq!(min_out.details_json["match_count"], 1);
    assert_eq!(min_out.details_json["matches"][0]["column"], 50_000);
    assert_eq!(
        min_out.details_json["matches"][0]["line_text"]
            .as_str()
            .unwrap()
            .len(),
        MAX_GREP_LINE_BYTES
    );
    assert!(
        text_of(&min_out).len() <= MAX_GREP_LINE_BYTES + 128,
        "rendered text must stay bounded, got {}",
        text_of(&min_out).len()
    );

    // 2. Total `ToolOutput` byte cap bounds both `content_blocks` and `details_json` and offers
    //    clean pagination via `next_offset`.
    let mut big_broker = MockGrepBroker::new("workspace", 5);
    let long_match_line = format!("HIT_TOKEN {}", "z".repeat(MAX_GREP_LINE_BYTES));
    for idx in 0..220_usize {
        big_broker.insert(&format!("f_{idx:03}.txt"), &format!("{long_match_line}\n"));
    }
    let big_proxy = Arc::new(big_broker);
    let capped_out = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "HIT_TOKEN",
                    "limit": 500
                }),
                5,
            ),
            make_ctx(big_proxy.clone()),
        )
        .await
        .expect("large match set must cap cleanly");

    let first_count = capped_out.details_json["match_count"].as_u64().unwrap();
    assert!(first_count > 0 && first_count < 220);
    assert_eq!(capped_out.details_json["total_matches"], 220);
    assert_eq!(capped_out.details_json["truncated"], true);
    assert_eq!(capped_out.details_json["output_truncated"], true);
    assert_eq!(capped_out.details_json["has_more"], true);
    assert_eq!(capped_out.details_json["next_offset"], first_count);
    assert!(
        text_of(&capped_out).len() <= MAX_GREP_OUTPUT_BYTES + 256,
        "output text exceeded cap: {}",
        text_of(&capped_out).len()
    );

    // Paginating from `next_offset` continues seamlessly.
    let next_page = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "HIT_TOKEN",
                    "offset": first_count,
                    "limit": 500
                }),
                5,
            ),
            make_ctx(big_proxy),
        )
        .await
        .expect("second page after output cap must succeed");
    assert!(next_page.details_json["match_count"].as_u64().unwrap() > 0);

    // 3. Cumulative on-demand file-text load budget caps total `fs_read` bytes across a page
    //    even when every matched file is multi-megabyte and `context_lines > 0`.
    let mut heavy_broker = MockGrepBroker::new("workspace", 5);
    let pad_line = format!("{}\n", "p".repeat(1023));
    let mut big_content = String::with_capacity(2_600_000);
    big_content.push_str("ctx_before\nHEAVY_NEEDLE\nctx_after\n");
    while big_content.len() < 2_500_000 {
        big_content.push_str(&pad_line);
    }
    for idx in 0..9_usize {
        heavy_broker.insert(&format!("heavy_{idx}.txt"), &big_content);
    }
    let heavy_proxy = Arc::new(heavy_broker);
    let loaded_texts = Arc::new(Mutex::new(0_usize));
    let loaded_clone = Arc::clone(&loaded_texts);
    let heavy_tool = GrepTool::new().with_provenance_recorder(Arc::new(move |rec| {
        if let Some(ref txt) = rec.file_text {
            *loaded_clone.lock().unwrap() += txt.len();
        }
    }));

    let heavy_out = heavy_tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "HEAVY_NEEDLE",
                    "context_lines": 1,
                    "limit": 20
                }),
                5,
            ),
            make_ctx(heavy_proxy.clone()),
        )
        .await
        .expect("heavy multi-file grep must stay within cumulative byte budget");

    assert_eq!(heavy_out.details_json["match_count"], 9);
    let cumulative_provenance_bytes = *loaded_texts.lock().unwrap();
    assert!(
        cumulative_provenance_bytes <= MAX_GREP_TOTAL_FILE_TEXT_BYTES,
        "cumulative loaded file text ({cumulative_provenance_bytes}) exceeded cap ({MAX_GREP_TOTAL_FILE_TEXT_BYTES})"
    );
    assert!(
        heavy_proxy.total_read_bytes.load(Ordering::Relaxed)
            <= (MAX_GREP_TOTAL_FILE_TEXT_BYTES + 1024 * 1024) as u64,
        "broker fs_read bytes exceeded cumulative cap"
    );
}
