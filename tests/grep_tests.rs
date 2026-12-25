//! Integration tests for strictly brokered `grep` tool behavior.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, AuthorizationBinding, BranchId, CapabilityEpoch, CapabilitySpec, ContentBlock,
    ContentDigest, FsConstraints, LeaseEpoch, LogicalCallId, PolicyEpoch, RelativeResourcePath,
    ResourceHandleId, SessionId, ToolInvocation, TurnId,
};
use oms_sdk::{
    CancelSignal, EarlierSettled, HostCapProxy, HostFsGrepMatch, HostFsGrepRequest,
    HostFsGrepResponse, HostFsListRequest, HostFsListResponse, HostFsReadRequest,
    HostFsReadResponse, ProgressReporter, SdkError, Tool, ToolExecutionContext,
};
use oms_tool_files::{
    GrepProvenanceRecord, GrepTool, MAX_GREP_LINE_BYTES, MAX_GREP_OUTPUT_BYTES,
    MAX_GREP_TOTAL_FILE_TEXT_BYTES, compute_hashline_tag, format_hashline_line,
};

struct MockGrepBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    expected_policy: PolicyEpoch,
    expected_capability: CapabilityEpoch,
    files: BTreeMap<String, String>,
    truncate_lines_to: Option<usize>,
    broker_match_cap: Option<usize>,
    skipped_entries: u64,
    total_read_bytes: AtomicU64,
    out_of_scope_paths: Vec<&'static str>,
    text_after_search: Option<&'static str>,
    denied_read: Option<&'static str>,
    read_paths: Mutex<Vec<String>>,
}

impl MockGrepBroker {
    fn new(allowed_root: &str, expected_lease: u64) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(expected_lease),
            expected_policy: PolicyEpoch::initial(),
            expected_capability: CapabilityEpoch::initial(),
            files: BTreeMap::new(),
            truncate_lines_to: Some(MAX_GREP_LINE_BYTES),
            broker_match_cap: None,
            skipped_entries: 0,
            total_read_bytes: AtomicU64::new(0),
            out_of_scope_paths: Vec::new(),
            text_after_search: None,
            denied_read: None,
            read_paths: Mutex::new(Vec::new()),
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
        self.read_paths
            .lock()
            .unwrap()
            .push(req.relative_path.as_str().to_owned());
        if self.denied_read == Some(req.relative_path.as_str()) {
            return Err(SdkError::CapabilityDenied("denied file".into()));
        }
        let Some(text) = self.files.get(req.relative_path.as_str()) else {
            return Err(SdkError::NotFound(req.relative_path.as_str().to_owned()));
        };
        let bytes = self.text_after_search.unwrap_or(text).as_bytes();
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

        let mut matches: Vec<HostFsGrepMatch> = self
            .out_of_scope_paths
            .iter()
            .map(|path| HostFsGrepMatch {
                relative_path: RelativeResourcePath::parse(path).unwrap(),
                line_number: 1,
                column: None,
                line_text: "needle outside".to_owned(),
                line_truncated: false,
            })
            .collect();
        let mut scanned = 0_u64;
        for (path, text) in &self.files {
            if !scope.is_empty() && path != scope && !path.starts_with(&format!("{scope}/")) {
                continue;
            }
            scanned = scanned.saturating_add(1);
            for (idx, line) in text.lines().enumerate() {
                if let Some(found) = compiled.find(line) {
                    let (line_text, line_truncated) = match self.truncate_lines_to {
                        Some(limit) if line.len() > limit => {
                            let mut cut = limit;
                            while cut > 0 && !line.is_char_boundary(cut) {
                                cut -= 1;
                            }
                            (line.get(..cut).unwrap_or_default().to_owned(), true)
                        }
                        _ => (line.to_owned(), false),
                    };
                    matches.push(HostFsGrepMatch {
                        relative_path: RelativeResourcePath::parse(path).unwrap(),
                        line_number: (idx + 1) as u64,
                        column: u32::try_from(found.start()).ok(),
                        line_text,
                        line_truncated,
                    });
                }
            }
        }
        let max = self
            .broker_match_cap
            .map_or(req.max_matches as usize, |cap| {
                cap.min(req.max_matches as usize)
            });
        let truncated = matches.len() > max;
        matches.truncate(max);
        Ok(HostFsGrepResponse {
            matches,
            truncated,
            files_scanned: scanned,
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
    let granted_capabilities = GrepTool::new()
        .invocation_capabilities(&arguments_json)
        .unwrap_or_default();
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
async fn grep_marks_truncated_long_lines_and_excludes_them_from_seen_lines() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    let long_line = format!("NEEDLE_LONG {}", "a".repeat(4_994));
    assert_eq!(long_line.len(), 5_006);
    let source = format!("short_before\n{long_line}\nshort_after\n");
    broker.insert("src/long.rs", &source);
    let proxy = Arc::new(broker);

    let records = Arc::new(Mutex::new(Vec::<GrepProvenanceRecord>::new()));
    let rec_clone = Arc::clone(&records);

    let tool = GrepTool::new().with_provenance_recorder(Arc::new(move |record| {
        rec_clone.lock().unwrap().push(record.clone());
    }));

    let out = tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "NEEDLE_LONG",
                    "context_lines": 1
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("grep on 5006-byte line must succeed");

    let text = text_of(&out);
    assert!(
        text.contains("2:(truncated)|NEEDLE_LONG ") && text.contains("… [truncated]"),
        "truncated line must be visibly marked without a fake 4-hex hashline tag: {text}"
    );
    assert_eq!(out.details_json["truncated"], true);
    assert_eq!(out.details_json["line_truncated"], true);
    assert_eq!(out.details_json["matches"][0]["line_truncated"], true);

    // Complete context lines (1 and 3) are recorded as seen, while truncated line 2 is omitted!
    let recs = records.lock().unwrap();
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].seen_lines, vec![1, 3]);
}

#[tokio::test]
async fn grep_invokes_provenance_recorder_for_complete_lines() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    let source = "l1\nl2\nmatch_here\nl4\nl5\n";
    broker.insert("src/prov.rs", source);
    let proxy = Arc::new(broker);

    let records = Arc::new(Mutex::new(Vec::<GrepProvenanceRecord>::new()));
    let rec_clone = Arc::clone(&records);

    let tool = GrepTool::new().with_provenance_recorder(Arc::new(move |record| {
        rec_clone.lock().unwrap().push(record.clone());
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
    let snap = recs[0]
        .snapshot
        .as_ref()
        .expect("file snapshot must be attached when full file text is loaded");
    assert_eq!(snap.file_text, source);
    assert_eq!(snap.file_hash, compute_hashline_tag(source));
    assert_eq!(recs[0].seen_lines, vec![2, 3, 4]);
}

#[tokio::test]
async fn grep_enforces_granted_capabilities_without_empty_bypass_and_propagates_security_denials() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    broker.insert("visible.txt", "secret_token\n");
    let proxy = Arc::new(broker);

    // 1. Empty `granted_capabilities` MUST fail closed (`CS-34`).
    let mut empty_grant = make_invocation(serde_json::json!({ "pattern": "secret_token" }), 5);
    empty_grant.granted_capabilities.clear();
    let err = GrepTool::new()
        .execute(empty_grant, make_ctx(proxy.clone()))
        .await
        .expect_err("empty granted_capabilities must fail closed");
    assert!(matches!(err, SdkError::CapabilityDenied(_)));

    // 2. Extension-restricted grant fails closed for grep.
    let mut restricted = make_invocation(serde_json::json!({ "pattern": "secret_token" }), 5);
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
    let err = GrepTool::new()
        .execute(restricted, make_ctx(proxy.clone()))
        .await
        .expect_err("extension-restricted grant must fail closed");
    assert!(matches!(err, SdkError::CapabilityDenied(_)));

    // 3. Stale lease epoch fails closed.
    let stale_err = GrepTool::new()
        .execute(
            make_invocation(serde_json::json!({ "pattern": "secret_token" }), 999),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("stale epoch must fail closed");
    assert!(matches!(stale_err, SdkError::StaleEpoch(_)));

    // 4. Unauthorized root fails closed.
    let unauth_err = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "root_handle": "other-root",
                    "pattern": "secret_token"
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect_err("unauthorized root must fail closed");
    assert!(matches!(unauth_err, SdkError::CapabilityDenied(_)));
}

#[tokio::test]
async fn grep_drops_matches_outside_of_its_scope_and_does_not_read_their_files() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    broker.out_of_scope_paths = vec!["other/secret.txt", "src2/a.rs", "src/a.rs.bak"];
    for path in ["src/a.rs", "other/secret.txt", "src2/a.rs", "src/a.rs.bak"] {
        broker.insert(path, "needle\n");
    }
    let proxy = Arc::new(broker);

    let output = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({ "pattern": "needle", "path": "src/a.rs", "context_lines": 1 }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .unwrap();

    assert_eq!(output.details_json["match_count"], 1);
    assert_eq!(output.details_json["matches"][0]["path"], "src/a.rs");
    assert!(!text_of(&output).contains("outside"));
    assert_eq!(*proxy.read_paths.lock().unwrap(), ["src/a.rs"]);
}

#[tokio::test]
async fn grep_shows_the_found_line_of_a_file_that_changed_after_the_search() {
    for text_after_search in ["one\n", "one\ntwo\nother\n"] {
        let mut broker = MockGrepBroker::new("workspace", 5);
        broker.insert("a.txt", "one\ntwo\nneedle\n");
        broker.text_after_search = Some(text_after_search);
        let arguments =
            serde_json::json!({ "pattern": "needle", "context_lines": 1, "hashline": false });
        let output = GrepTool::new()
            .execute(make_invocation(arguments, 5), make_ctx(Arc::new(broker)))
            .await
            .unwrap();
        assert_eq!(output.details_json["match_count"], 1);
        assert_eq!(text_of(&output), "[a.txt]\n3:needle");
    }
}

#[tokio::test]
async fn grep_keeps_context_and_tag_of_a_first_line_with_a_byte_order_mark() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    broker.insert("a.txt", "\u{feff}needle\nnext\n");
    let arguments =
        serde_json::json!({ "pattern": "needle", "context_lines": 1, "hashline": false });
    let output = GrepTool::new()
        .execute(make_invocation(arguments, 5), make_ctx(Arc::new(broker)))
        .await
        .unwrap();
    let tag = compute_hashline_tag("needle\nnext\n");
    assert_eq!(text_of(&output), format!("[a.txt#{tag}]\n1:needle\n2-next"));
}

#[tokio::test]
async fn grep_records_nothing_when_a_later_file_fails() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    broker.insert("a.txt", "needle\n");
    broker.insert("b.txt", "needle\n");
    broker.denied_read = Some("b.txt");
    let recorded = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&recorded);
    let tool = GrepTool::new().with_provenance_recorder(Arc::new(move |_| {
        counter.fetch_add(1, Ordering::Relaxed);
    }));
    let result = tool
        .execute(
            make_invocation(serde_json::json!({ "pattern": "needle" }), 5),
            make_ctx(Arc::new(broker)),
        )
        .await;
    assert!(matches!(result, Err(SdkError::CapabilityDenied(_))));
    assert_eq!(recorded.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn grep_counts_the_escapes_of_its_json_against_the_output_limit() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    broker.insert("a.txt", &format!("{}\n", "\"".repeat(2000)).repeat(120));
    let arguments = serde_json::json!({
        "pattern": "\"",
        "path": "a.txt",
        "max_matches_per_file": 200,
        "limit": 500
    });
    let output = GrepTool::new()
        .execute(make_invocation(arguments, 5), make_ctx(Arc::new(broker)))
        .await
        .unwrap();
    assert_eq!(output.details_json["output_truncated"], true);
    assert!(output.details_json["matches"].to_string().len() <= MAX_GREP_OUTPUT_BYTES + 2);
}

#[tokio::test]
async fn grep_page_past_the_end_still_reports_capped_files() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    broker.insert("a.txt", "needle\nneedle\n");
    let output = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({ "pattern": "needle", "max_matches_per_file": 1, "offset": 1 }),
                5,
            ),
            make_ctx(Arc::new(broker)),
        )
        .await
        .unwrap();
    assert_eq!(output.details_json["match_count"], 0);
    assert_eq!(output.details_json["truncated"], true);
}

#[tokio::test]
async fn grep_preserves_broker_matches_past_truncated_line_column_boundary() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    let prefix = "a".repeat(3_000);
    let long_line = format!("{prefix}DEEP_NEEDLE_TAIL\n");
    broker.insert("minified.js", &long_line);
    let proxy = Arc::new(broker);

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
    assert_eq!(out.details_json["truncated"], true);
    assert_eq!(out.details_json["line_truncated"], true);
    assert!(text_of(&out).contains("… [truncated]"));
}

#[tokio::test]
async fn grep_rejects_removed_unsupported_flags_and_emits_truthful_gitignore_note() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    broker.insert(".gitignore", "ignored/\n");
    broker.insert("src/main.rs", "fn main() {}\n");
    let proxy = Arc::new(broker);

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
            .expect_err("unsupported schema flags must fail closed");
        assert!(
            matches!(err, SdkError::InvalidArgument(_)),
            "expected InvalidArgument for {unsupported_args}, got {err:?}"
        );
    }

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
    assert!(!hint.contains("respect_gitignore: false"));
}

#[tokio::test]
async fn grep_bounds_total_output_bytes_and_cumulative_file_loads() {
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

    // Cumulative on-demand file-text load budget caps total `fs_read` bytes across a page.
    let mut heavy_broker = MockGrepBroker::new("workspace", 5);
    let pad_line = format!("{}\n", "p".repeat(1023));
    let mut big_content = String::with_capacity(950_000);
    big_content.push_str("ctx_before\nHEAVY_NEEDLE\nctx_after\n");
    while big_content.len() < 900_000 {
        big_content.push_str(&pad_line);
    }
    for idx in 0..22_usize {
        heavy_broker.insert(&format!("heavy_{idx:02}.txt"), &big_content);
    }
    let heavy_proxy = Arc::new(heavy_broker);
    let loaded_texts = Arc::new(Mutex::new(0_usize));
    let loaded_clone = Arc::clone(&loaded_texts);
    let heavy_tool = GrepTool::new().with_provenance_recorder(Arc::new(move |rec| {
        if let Some(ref snap) = rec.snapshot {
            *loaded_clone.lock().unwrap() += snap.file_text.len();
        }
    }));

    let heavy_out = heavy_tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "HEAVY_NEEDLE",
                    "context_lines": 1,
                    "limit": 25
                }),
                5,
            ),
            make_ctx(heavy_proxy.clone()),
        )
        .await
        .expect("heavy multi-file grep must stay within cumulative byte budget");

    assert_eq!(heavy_out.details_json["match_count"], 22);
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

#[tokio::test]
async fn grep_reports_early_broker_truncation_when_local_filters_leave_zero_matches() {
    let mut broker = MockGrepBroker::new("workspace", 5);
    let mut big = String::new();
    for idx in 1..=3_000_usize {
        use std::fmt::Write as _;
        writeln!(big, "let line_{idx} = {idx};").unwrap();
    }
    broker.insert("big.rs", &big);
    broker.insert("z_other.rs", "let target = 99;\n");
    broker.broker_match_cap = Some(1_000);
    let proxy = Arc::new(broker);

    // 1. Line range past the broker's 1,000-match cap must report early truncation, not "No matches found."
    let range_out = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "let",
                    "path": "big.rs:2500-2510"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("line-range grep past broker cap must succeed");
    assert_eq!(range_out.details_json["match_count"], 0);
    assert_eq!(range_out.details_json["truncated"], true);
    assert_eq!(range_out.details_json["has_more"], true);
    let range_text = text_of(&range_out);
    assert!(
        range_text.contains("stopped early") && !range_text.starts_with("No matches found."),
        "must warn about early broker truncation: {range_text}"
    );

    // 2. `exclude` filtering out all 1,000 broker matches must also report early truncation.
    let excl_out = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "let",
                    "exclude": ["big.rs"]
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("excluded grep past broker cap must succeed");
    assert_eq!(excl_out.details_json["match_count"], 0);
    assert_eq!(excl_out.details_json["truncated"], true);
    assert_eq!(excl_out.details_json["has_more"], true);
    assert!(text_of(&excl_out).contains("stopped early"));
}

#[tokio::test]
async fn grep_marks_multibyte_utf8_broker_truncated_line_below_byte_cap_and_surfaces_skipped_entries()
 {
    let mut broker = MockGrepBroker::new("workspace", 5);
    // 2,000 3-byte Korean characters (6,000 bytes) cut at UTF-8 char boundary -> 2,046 bytes (< 2,048).
    let korean_long = format!("한{}", "가".repeat(1_999));
    broker.insert("i18n/korean.txt", &format!("{korean_long}\n"));
    // Exact 2,048-byte untruncated ASCII line must NOT be falsely marked as truncated.
    let exact_cap = format!("EXACT_{}", "a".repeat(MAX_GREP_LINE_BYTES - 6));
    assert_eq!(exact_cap.len(), MAX_GREP_LINE_BYTES);
    broker.insert("ascii/exact.txt", &format!("{exact_cap}\n"));
    broker.skipped_entries = 2;
    let proxy = Arc::new(broker);

    let korean_out = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "한",
                    "path": "i18n/korean.txt"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("multibyte Korean grep must succeed");
    assert_eq!(korean_out.details_json["truncated"], true);
    assert_eq!(korean_out.details_json["line_truncated"], true);
    assert_eq!(
        korean_out.details_json["matches"][0]["line_truncated"],
        true
    );
    assert_eq!(korean_out.details_json["skipped_entries"], 2);
    let korean_line_len = korean_out.details_json["matches"][0]["line_text"]
        .as_str()
        .unwrap()
        .len();
    assert!(
        korean_line_len < MAX_GREP_LINE_BYTES,
        "expected multibyte cut strictly below MAX_GREP_LINE_BYTES, got {korean_line_len}"
    );
    let korean_text = text_of(&korean_out);
    assert!(
        korean_text.contains("1:(truncated)|한") && korean_text.contains("… [truncated]"),
        "truncated multibyte line must omit fake 4-hex tag and mark truncation: {korean_text}"
    );
    assert!(
        korean_text.contains("2 workspace entries could not be read or were skipped"),
        "non-empty grep must report skipped_entries: {korean_text}"
    );

    let exact_out = GrepTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "pattern": "EXACT_",
                    "path": "ascii/exact.txt"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("exact 2048-byte untruncated line must succeed");
    assert_eq!(exact_out.details_json["line_truncated"], false);
    assert_eq!(
        exact_out.details_json["matches"][0]["line_truncated"],
        false
    );
    assert!(
        !text_of(&exact_out).contains("(truncated)"),
        "exact 2048-byte untruncated line must not be falsely flagged as truncated"
    );

    let zero_out = GrepTool::new()
        .execute(
            make_invocation(serde_json::json!({ "pattern": "does_not_exist_xyz" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect("zero-hit grep with skipped entries must succeed");
    assert_eq!(zero_out.details_json["skipped_entries"], 2);
    assert!(
        text_of(&zero_out).contains("2 workspace entries could not be read or were skipped"),
        "empty grep must report skipped_entries: {}",
        text_of(&zero_out)
    );
}
