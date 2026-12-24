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
    ArtifactDigest, AuthorizationBinding, BranchId, CapabilityEpoch, ContentBlock, ContentDigest,
    LeaseEpoch, LogicalCallId, PolicyEpoch, RelativeResourcePath, ResourceHandleId, SessionId,
    ToolInvocation, TurnId,
};
use oms_platform_fs_safe::SafeDir;
use oms_sdk::{
    CancelSignal, EarlierSettled, HostCapProxy, HostFsGrepMatch, HostFsGrepRequest,
    HostFsGrepResponse, HostFsListRequest, HostFsListResponse, HostFsReadRequest,
    HostFsReadResponse, ProgressReporter, SdkError, Tool, ToolExecutionContext,
};
use oms_tool_files::{GrepProvenanceRecord, GrepTool, compute_hashline_tag, format_hashline_line};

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
    files: BTreeMap<String, String>,
    support_fs_grep: bool,
}

impl MockGrepBroker {
    fn new(allowed_root: &str, expected_lease: u64) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(expected_lease),
            files: BTreeMap::new(),
            support_fs_grep: true,
        }
    }

    fn insert(&mut self, path: &str, content: &str) {
        self.files.insert(path.to_owned(), content.to_owned());
    }
}

#[async_trait]
impl HostCapProxy for MockGrepBroker {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        if req.root_handle != self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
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

    async fn fs_grep(&self, req: HostFsGrepRequest) -> Result<HostFsGrepResponse, SdkError> {
        if !self.support_fs_grep {
            return Err(SdkError::CapabilityDenied(
                "fs_grep is not supported by this HostCapProxy".into(),
            ));
        }
        if req.root_handle != self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }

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
                    matches.push(HostFsGrepMatch {
                        relative_path: RelativeResourcePath::parse(path).unwrap(),
                        line_number: (idx + 1) as u64,
                        column: u32::try_from(found.start()).ok(),
                        line_text: line.to_owned(),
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

fn make_invocation(arguments_json: serde_json::Value, lease_epoch: u64) -> ToolInvocation {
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
    let mut proxy = MockGrepBroker::new("workspace", 5);
    proxy.support_fs_grep = false; // Triggers confined SafeDir fallback when registered.
    let tool =
        GrepTool::new().with_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);

    // 1. Default `respect_gitignore: true` finds 0 matches and surfaces fallback hint.
    let zero_out = tool
        .execute(
            make_invocation(serde_json::json!({ "pattern": "special_ignored_token" }), 5),
            make_ctx(Arc::new(proxy)),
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
    let mut proxy_two = MockGrepBroker::new("workspace", 5);
    proxy_two.support_fs_grep = false;
    let found_out = tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "special_ignored_token",
                    "respect_gitignore": false
                }),
                5,
            ),
            make_ctx(Arc::new(proxy_two)),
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
    let tool = GrepTool::new()
        .with_direct_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);
    let proxy = Arc::new(oms_sdk::DenyAllHostCapProxy::new("direct-local-test"));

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
