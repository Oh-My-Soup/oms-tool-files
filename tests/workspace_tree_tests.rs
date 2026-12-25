//! Integration tests for confined recursive mtime-sorted workspace trees (`WorkspaceTree`,
//! `build_workspace_tree`, `render_startup_workspace_tree`, and `WorkspaceTreeTool`).

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ArtifactDigest, AuthorizationBinding, BranchId, CapabilityEpoch,
    CapabilitySpec, ContentBlock, ContentDigest, FsConstraints, LeaseEpoch, LogicalCallId,
    MountMode, PolicyEpoch, RelativeResourcePath, ResourceHandleId, SchedulingClass, SessionId,
    ToolInvocation, TurnId,
};
use oms_platform_fs_safe::{
    ConfinedRoot, DEFAULT_WALK_MAX_DEPTH, EntryKind, FsSafeError, SafeDir, WalkConfig, glob_match,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, HostCapProxy, HostFsDirEntry,
    HostFsEntryKind, HostFsGlobEntry, HostFsGlobRequest, HostFsGlobResponse, HostFsListRequest,
    HostFsListResponse, HostFsReadRequest, HostFsReadResponse, HostFsStatRequest,
    HostFsStatResponse, ProgressReporter, SdkError, Tool, ToolExecutionContext,
    fs_grant::{authorize_fs_glob, authorize_fs_list, authorize_fs_read, authorize_fs_stat},
};
use oms_tool_files::{
    BrokeredWorkspaceTreeRequest, DEFAULT_ROOT_HANDLE, GlobFilterSet, TreeMetadataMode,
    TreeRenderStyle, TreeSortOrder, TreeTruncationReason, WORKSPACE_TREE_TOOL_ID, WorkspaceTree,
    WorkspaceTreeConfig, WorkspaceTreeEntryKind, WorkspaceTreeTool, build_workspace_tree,
    build_workspace_tree_scoped, build_workspace_tree_via_broker, format_byte_size,
    format_unix_ms_utc, render_startup_workspace_tree,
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
            "oms-tool-files-tree-{label}-{}-{nanos}-{id}",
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

fn write_file_with_mtime(root: &Path, rel: &str, content: &str, mtime: SystemTime) {
    let full = root.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(&full, content).unwrap();
    let handle = fs::File::options().write(true).open(&full).unwrap();
    handle.set_modified(mtime).unwrap();
}

/// Wine has neither native Windows junctions nor full symlink semantics.
fn is_wine() -> bool {
    cfg!(windows) && Path::new(r"C:\windows\system32\winecfg.exe").exists()
}

/// Create a directory link (symlink on Unix, unprivileged junction on Windows).
fn link_dir(target: &Path, link: &Path) {
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).unwrap();
    #[cfg(windows)]
    {
        let output = std::process::Command::new("cmd")
            .args(["/d", "/c", "mklink", "/j"])
            .args([link, target])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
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
        tool_id: WORKSPACE_TREE_TOOL_ID.to_owned(),
        arguments_json,
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: Some(AuthorizationBinding {
            module_digest: ArtifactDigest::sha256_of(b"oms-tool-files"),
            tool_id: WORKSPACE_TREE_TOOL_ID.to_owned(),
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
        other => panic!("expected text content block, got {other:?}"),
    }
}

struct MockTreeEntry {
    kind: HostFsEntryKind,
    byte_size: u64,
    mtime_ms: Option<u64>,
}

struct MockGlobStatBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    expected_policy: PolicyEpoch,
    expected_capability: CapabilityEpoch,
    entries: BTreeMap<String, MockTreeEntry>,
    force_truncated: bool,
}

impl MockGlobStatBroker {
    fn new(allowed_root: &str, lease: u64) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(lease),
            expected_policy: PolicyEpoch::initial(),
            expected_capability: CapabilityEpoch::initial(),
            entries: BTreeMap::new(),
            force_truncated: false,
        }
    }

    fn add_file(&mut self, path: &str, byte_size: u64, mtime_ms: Option<u64>) {
        self.entries.insert(
            path.to_owned(),
            MockTreeEntry {
                kind: HostFsEntryKind::File,
                byte_size,
                mtime_ms,
            },
        );
    }

    fn add_dir(&mut self, path: &str, mtime_ms: Option<u64>) {
        self.entries.insert(
            path.to_owned(),
            MockTreeEntry {
                kind: HostFsEntryKind::Directory,
                byte_size: 0,
                mtime_ms,
            },
        );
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
        if lease_epoch != self.expected_lease
            || policy_epoch != self.expected_policy
            || capability_epoch != self.expected_capability
        {
            return Err(SdkError::StaleEpoch("stale fencing epoch".into()));
        }
        Ok(())
    }
}

#[async_trait]
impl HostCapProxy for MockGlobStatBroker {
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
        let max = req.max_results as usize;
        let truncated = self.force_truncated || results.len() > max;
        results.truncate(max);
        Ok(HostFsGlobResponse {
            entries: results,
            truncated,
            skipped_entries: 0,
        })
    }
}

/// Real `ConfinedRoot`-backed `HostCapProxy` implementing only `fs_list` + `fs_read` (inheriting
/// default unsupported `fs_glob` and `fs_stat`), mirroring out-of-process confined RPC brokers.
struct ConfinedListReadBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    confined_root: ConfinedRoot,
}

impl ConfinedListReadBroker {
    fn new(allowed_root: &str, lease: u64, root_path: &Path) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(lease),
            confined_root: ConfinedRoot::open(root_path).unwrap(),
        }
    }

    fn map_err(err: FsSafeError) -> SdkError {
        match err {
            FsSafeError::PathTraversal { .. }
            | FsSafeError::AbsolutePathNotAllowed { .. }
            | FsSafeError::SymlinkBlocked { .. }
            | FsSafeError::PathEscape { .. }
            | FsSafeError::PermissionDenied { .. }
            | FsSafeError::ReservedMetadataPath { .. } => {
                SdkError::CapabilityDenied(err.to_string())
            }
            FsSafeError::NotFound { .. } => SdkError::NotFound(err.to_string()),
            FsSafeError::InvalidPath { .. }
            | FsSafeError::NotARegularFile { .. }
            | FsSafeError::NotADirectory { .. } => SdkError::InvalidArgument(err.to_string()),
            other => SdkError::Internal(other.to_string()),
        }
    }
}

#[async_trait]
impl HostCapProxy for ConfinedListReadBroker {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        if req.root_handle != self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        let bounded = self
            .confined_root
            .read_file_bounded(req.relative_path.as_str(), req.max_bytes as usize)
            .map_err(Self::map_err)?;
        Ok(HostFsReadResponse {
            content: bounded.bytes,
            eof: !bounded.truncated,
            total_size: bounded.total_size_bytes,
        })
    }

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        if req.root_handle != self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        let page = self
            .confined_root
            .list_dir_page_bounded(req.relative_path.as_str(), req.max_entries as usize)
            .map_err(Self::map_err)?;
        Ok(HostFsListResponse {
            entries: page
                .entries
                .into_iter()
                .map(|entry| HostFsDirEntry {
                    name: entry.name,
                    is_dir: entry.kind == EntryKind::Directory,
                    byte_size: entry.size_bytes.unwrap_or(0),
                })
                .collect(),
            truncated: page.truncated,
        })
    }
}

struct MinimalListOnlyBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    expected_policy: PolicyEpoch,
    expected_capability: CapabilityEpoch,
    allow_list_dir: bool,
    allow_subdirectories: bool,
    denied_dirs: Vec<String>,
    not_found_dirs: Vec<String>,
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
            denied_dirs: Vec::new(),
            not_found_dirs: Vec::new(),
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
        if req.lease_epoch != self.expected_lease
            || req.policy_epoch != self.expected_policy
            || req.capability_epoch != self.expected_capability
        {
            return Err(SdkError::StaleEpoch("stale fencing epoch".into()));
        }
        if !self.allow_list_dir {
            return Err(SdkError::CapabilityDenied("allow_list_dir is false".into()));
        }
        if !self.allow_subdirectories && !req.relative_path.is_root() {
            return Err(SdkError::CapabilityDenied(
                "allow_subdirectories is false".into(),
            ));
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

struct PolicyDenyingGlobBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    fs_list_calls: AtomicU64,
}

impl PolicyDenyingGlobBroker {
    fn new(allowed_root: &str, lease: u64) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(lease),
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
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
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

#[test]
fn workspace_tree_prioritizes_recently_edited_files_and_propagates_directory_mtimes() {
    let dir = TempWorkspace::new("mtime-order");
    let now = SystemTime::now();

    // `alpha/nested/hot.rs` is the newest edited file; its mtime must propagate upward so
    // `alpha/` surfaces above `zeta.txt` and `beta/` (even though `beta` has an older file).
    write_file_with_mtime(
        dir.path(),
        "beta/cold.rs",
        "cold",
        now - Duration::from_secs(600),
    );
    write_file_with_mtime(dir.path(), "tie_b.txt", "b", now + Duration::from_secs(200));
    write_file_with_mtime(dir.path(), "tie_a.txt", "a", now + Duration::from_secs(200));
    write_file_with_mtime(
        dir.path(),
        "zeta.txt",
        "mid",
        now + Duration::from_secs(300),
    );
    write_file_with_mtime(
        dir.path(),
        "alpha/older.rs",
        "old",
        now + Duration::from_secs(50),
    );
    write_file_with_mtime(
        dir.path(),
        "alpha/nested/hot.rs",
        "hot",
        now + Duration::from_mins(15),
    );

    let safe_dir = SafeDir::open(dir.path()).unwrap();
    let tree = build_workspace_tree(&safe_dir, &WorkspaceTreeConfig::default()).unwrap();

    assert!(tree.ranked_by_mtime);
    assert!(!tree.truncated);

    let top_names: Vec<&str> = tree
        .root
        .children
        .iter()
        .map(|node| node.name.as_str())
        .collect();
    assert_eq!(
        top_names,
        vec!["alpha", "zeta.txt", "tie_a.txt", "tie_b.txt", "beta"]
    );

    // Inside `alpha/`, `nested/` (carrying `hot.rs`) must sort ahead of `older.rs`.
    let alpha_children: Vec<&str> = tree.root.children[0]
        .children
        .iter()
        .map(|node| node.name.as_str())
        .collect();
    assert_eq!(alpha_children, vec!["nested", "older.rs"]);

    // Lexical sort mode orders deterministically by name regardless of mtime.
    let lexical = build_workspace_tree(
        &safe_dir,
        &WorkspaceTreeConfig::default().with_sort_order(TreeSortOrder::Lexical),
    )
    .unwrap();
    let lex_names: Vec<&str> = lexical
        .root
        .children
        .iter()
        .map(|node| node.name.as_str())
        .collect();
    assert_eq!(
        lex_names,
        vec!["alpha", "beta", "tie_a.txt", "tie_b.txt", "zeta.txt"]
    );
    assert!(!lexical.ranked_by_mtime);
}

#[test]
fn workspace_tree_enforces_max_depth_and_emits_depth_truncation_marker() {
    let dir = TempWorkspace::new("max-depth");
    fs::create_dir_all(dir.path().join("a/b/c/d")).unwrap();
    fs::write(dir.path().join("top.txt"), "top").unwrap();
    fs::write(dir.path().join("a/b/c/d/deep.txt"), "deep").unwrap();

    let safe_dir = SafeDir::open(dir.path()).unwrap();

    // Depth 2 retains `a/` (depth 1) and `a/b/` (depth 2) while eliding `c/`, `d/`, `deep.txt`.
    let depth_two =
        build_workspace_tree(&safe_dir, &WorkspaceTreeConfig::default().with_max_depth(2)).unwrap();
    assert!(depth_two.truncated);
    assert!(
        depth_two
            .truncation_reasons
            .contains(&TreeTruncationReason::MaxDepth)
    );
    assert!(depth_two.rendered.contains("top.txt"));
    assert!(depth_two.rendered.contains("a/"));
    assert!(depth_two.rendered.contains("b/"));
    assert!(!depth_two.rendered.contains("c/"));
    assert!(!depth_two.rendered.contains("deep.txt"));
    assert!(depth_two.rendered.contains("max_depth=2"));

    let dir_a = depth_two
        .root
        .children
        .iter()
        .find(|node| node.name == "a")
        .unwrap();
    let dir_b = dir_a.children.iter().find(|node| node.name == "b").unwrap();
    assert!(dir_b.depth_limited);

    // Depth 0 renders only root `.` and flags depth truncation when children exist.
    let depth_zero =
        build_workspace_tree(&safe_dir, &WorkspaceTreeConfig::default().with_max_depth(0)).unwrap();
    assert_eq!(depth_zero.total_entries, 0);
    assert!(depth_zero.root.depth_limited);
    assert!(depth_zero.truncated);
    assert!(depth_zero.rendered.contains("max_depth=0"));

    // Depth 0 on an empty workspace is not truncated.
    let empty_dir = TempWorkspace::new("max-depth-empty");
    let empty_safe = SafeDir::open(empty_dir.path()).unwrap();
    let empty_zero = build_workspace_tree(
        &empty_safe,
        &WorkspaceTreeConfig::default().with_max_depth(0),
    )
    .unwrap();
    assert!(!empty_zero.truncated);
    assert_eq!(empty_zero.rendered, ".");
}

#[test]
fn workspace_tree_enforces_per_dir_limit_and_global_max_entries_truncation_markers() {
    let dir = TempWorkspace::new("limits");
    let now = SystemTime::now();

    // 15 files with distinct descending mtimes -> per_dir_limit=12 keeps newest 11 + `… 3 more` + oldest.
    for idx in 0..15_u64 {
        let name = format!("file-{idx:02}.txt");
        let ts = now + Duration::from_secs(1000 - idx * 10);
        write_file_with_mtime(dir.path(), &name, "body", ts);
    }

    let safe_dir = SafeDir::open(dir.path()).unwrap();
    let per_dir_tree = build_workspace_tree(&safe_dir, &WorkspaceTreeConfig::default()).unwrap();

    assert!(per_dir_tree.truncated);
    assert!(
        per_dir_tree
            .truncation_reasons
            .contains(&TreeTruncationReason::PerDirLimit)
    );
    assert_eq!(per_dir_tree.root.omitted_children, 3);
    assert!(per_dir_tree.rendered.contains("file-00.txt"));
    assert!(per_dir_tree.rendered.contains("file-10.txt"));
    assert!(!per_dir_tree.rendered.contains("file-11.txt"));
    assert!(!per_dir_tree.rendered.contains("file-13.txt"));
    assert!(per_dir_tree.rendered.contains("… 3 more"));
    assert!(per_dir_tree.rendered.contains("file-14.txt"));

    let lines: Vec<&str> = per_dir_tree.rendered.lines().collect();
    let marker_pos = lines
        .iter()
        .position(|line| line.contains("… 3 more"))
        .unwrap();
    let oldest_pos = lines
        .iter()
        .position(|line| line.contains("file-14.txt"))
        .unwrap();
    assert!(
        marker_pos < oldest_pos,
        "elision marker must appear before the preserved oldest entry"
    );

    // Nested tree under tight global `max_entries` must still surface recently edited deep file.
    let nested_dir = TempWorkspace::new("max-entries");
    for idx in 0..10_u64 {
        write_file_with_mtime(
            nested_dir.path(),
            &format!("docs/old-{idx:02}.md"),
            "old",
            now - Duration::from_secs(100 + idx),
        );
    }
    write_file_with_mtime(
        nested_dir.path(),
        "src/core/just_edited.rs",
        "hot",
        now + Duration::from_secs(2_000),
    );

    let nested_safe = SafeDir::open(nested_dir.path()).unwrap();
    let capped = build_workspace_tree(
        &nested_safe,
        &WorkspaceTreeConfig::default()
            .with_per_dir_limit(None)
            .with_max_entries(5),
    )
    .unwrap();
    assert!(capped.truncated);
    assert!(
        capped
            .truncation_reasons
            .contains(&TreeTruncationReason::MaxEntries)
    );
    assert_eq!(capped.total_entries, 5);
    assert!(capped.rendered.contains("just_edited.rs"));
    assert!(capped.rendered.contains("max_entries=5"));
    assert!(capped.rendered.contains("more"));
}

#[test]
fn workspace_tree_enforces_max_lines_and_max_output_bytes_caps() {
    let dir = TempWorkspace::new("line-and-byte-caps");
    for dir_idx in 0..10_u32 {
        for file_idx in 0..10_u32 {
            let rel = format!("pkg-{dir_idx:02}/日本語_file-{file_idx:02}.rs");
            let full = dir.path().join(rel);
            fs::create_dir_all(full.parent().unwrap()).unwrap();
            fs::write(full, "fn main() {}\n").unwrap();
        }
    }

    let safe_dir = SafeDir::open(dir.path()).unwrap();

    // Strict line cap preserves root & top-level entries while bounding total_lines <= 25.
    let line_capped = build_workspace_tree(
        &safe_dir,
        &WorkspaceTreeConfig::default().with_max_lines(Some(25)),
    )
    .unwrap();
    assert!(line_capped.truncated);
    assert!(
        line_capped
            .truncation_reasons
            .contains(&TreeTruncationReason::MaxLines)
    );
    assert!(line_capped.total_lines <= 25);
    assert!(line_capped.rendered.lines().count() <= 25);
    assert!(line_capped.rendered.contains("ln elided"));

    // Strict UTF-8 output byte cap never exceeds `max_output_bytes` or splits multi-byte chars.
    for budget in [250_usize, 80, 32, 10, 4, 1] {
        let byte_capped = build_workspace_tree(
            &safe_dir,
            &WorkspaceTreeConfig::default()
                .with_max_lines(None)
                .with_max_output_bytes(budget),
        )
        .unwrap();
        assert!(byte_capped.truncated);
        assert!(
            byte_capped
                .truncation_reasons
                .contains(&TreeTruncationReason::MaxOutputBytes)
        );
        assert_eq!(byte_capped.rendered_bytes, byte_capped.rendered.len());
        assert!(
            byte_capped.rendered.len() <= budget,
            "budget {budget} exceeded: {} bytes",
            byte_capped.rendered.len()
        );
        if budget >= 60 {
            assert!(byte_capped.rendered.contains("max_output_bytes"));
        }
    }
}

#[test]
fn workspace_tree_excludes_gitignore_dot_git_target_node_modules_and_ds_store() {
    let dir = TempWorkspace::new("ignores");
    fs::write(
        dir.path().join(".gitignore"),
        "*.log\nignored_dir/\nsrc/secret_gen.rs\n",
    )
    .unwrap();

    for rel in [
        "kept.rs",
        "src/lib.rs",
        "src/target",
        "src/secret_gen.rs",
        "debug.log",
        "ignored_dir/skip.rs",
        ".hidden.env",
        ".DS_Store",
        ".git/config",
        "target/debug/app",
        "node_modules/pkg/index.js",
        "dist/bundle.js",
        "build/artifact.o",
        ".venv/bin/python",
    ] {
        let full = dir.path().join(rel);
        fs::create_dir_all(full.parent().unwrap()).unwrap();
        fs::write(full, "data").unwrap();
    }

    let safe_dir = SafeDir::open(dir.path()).unwrap();

    // Default config honors `.gitignore`, default ignored dirs, and hides dotfiles, while
    // preserving a regular file named `target` (`src/target`).
    let default_tree = build_workspace_tree(&safe_dir, &WorkspaceTreeConfig::default()).unwrap();
    assert!(default_tree.rendered.contains("kept.rs"));
    assert!(default_tree.rendered.contains("lib.rs"));
    assert!(default_tree.rendered.contains("- target"));
    for excluded in [
        "secret_gen.rs",
        "debug.log",
        "ignored_dir",
        "skip.rs",
        ".hidden.env",
        ".DS_Store",
        ".git",
        "target/",
        "node_modules",
        "dist/",
        "build/",
        ".venv",
    ] {
        assert!(
            !default_tree.rendered.contains(excluded),
            "expected `{excluded}` to be excluded from:\n{}",
            default_tree.rendered
        );
    }

    // Disabling gitignore, default ignores, and hidden filtering exposes everything.
    let raw_tree = build_workspace_tree(
        &safe_dir,
        &WorkspaceTreeConfig::default()
            .with_respect_gitignore(false)
            .with_default_ignores(false)
            .with_include_hidden(true),
    )
    .unwrap();
    for shown in [
        "debug.log",
        "ignored_dir/",
        ".hidden.env",
        ".git/",
        "target/",
        "node_modules/",
    ] {
        assert!(
            raw_tree.rendered.contains(shown),
            "expected `{shown}` to be visible when ignores disabled:\n{}",
            raw_tree.rendered
        );
    }

    // Custom caller exclude patterns filter both root and scoped walks.
    let custom_excluded = build_workspace_tree(
        &safe_dir,
        &WorkspaceTreeConfig::default().with_exclude_patterns(vec!["kept.rs".to_owned()]),
    )
    .unwrap();
    assert!(!custom_excluded.rendered.contains("kept.rs"));
    assert!(custom_excluded.rendered.contains("lib.rs"));
}

#[tokio::test]
async fn workspace_tree_refuses_symlinks_and_proves_confinement() {
    if is_wine() {
        return;
    }
    let workspace = TempWorkspace::new("symlink-workspace");
    let outside = TempWorkspace::new("symlink-outside");
    let link_parent = TempWorkspace::new("symlink-root-holder");

    fs::write(workspace.path().join("inside.rs"), "pub fn ok() {}\n").unwrap();
    fs::create_dir_all(outside.path().join("nested")).unwrap();
    fs::write(outside.path().join("top_secret.txt"), "TOP_SECRET").unwrap();
    fs::write(outside.path().join("nested/hidden.txt"), "NESTED_SECRET").unwrap();

    // 1. Directory symlink inside workspace pointing to outside secret directory.
    let escape_dir = workspace.path().join("escape_dir");
    link_dir(outside.path(), &escape_dir);

    // 2. Symlink pointing to the workspace root itself.
    let root_symlink = link_parent.path().join("workspace_link");
    link_dir(workspace.path(), &root_symlink);

    // Barrier 1: Opening a symlinked root via `SafeDir::open` fails closed with `SymlinkBlocked`.
    let root_err = SafeDir::open(&root_symlink).expect_err("symlinked root must be refused");
    assert!(
        matches!(root_err, FsSafeError::SymlinkBlocked { .. }),
        "expected SymlinkBlocked, got {root_err:?}"
    );

    let safe_dir = Arc::new(SafeDir::open(workspace.path()).unwrap());

    // Barrier 2: Walking the workspace NEVER descends into `escape_dir` or leaks outside entries.
    let tree = build_workspace_tree(&safe_dir, &WorkspaceTreeConfig::default()).unwrap();
    assert!(tree.rendered.contains("inside.rs"));
    assert!(!tree.rendered.contains("top_secret.txt"));
    assert!(!tree.rendered.contains("hidden.txt"));
    assert!(!tree.rendered.contains("TOP_SECRET"));
    if let Some(link_node) = tree
        .root
        .children
        .iter()
        .find(|node| node.name == "escape_dir")
    {
        assert_eq!(link_node.kind, WorkspaceTreeEntryKind::Symlink);
        assert_eq!(link_node.children, []);
        assert_eq!(link_node.byte_size, 0);
    }

    // Barrier 3: Targeting `escape_dir` or `escape_dir/nested` directly fails closed.
    for target in ["escape_dir", "escape_dir/nested"] {
        let rel = RelativeResourcePath::parse(target).unwrap();
        let err = build_workspace_tree_scoped(&safe_dir, &rel, &WorkspaceTreeConfig::default())
            .expect_err("symlink subpath must be refused");
        assert!(
            matches!(err, SdkError::CapabilityDenied(_)),
            "expected CapabilityDenied for `{target}`, got {err:?}"
        );
    }

    // Barrier 4: Brokered `WorkspaceTreeTool` (both `ConfinedRoot` list broker and direct confined
    // root) refuses symlink subpaths and traversal paths fail-closed.
    let confined_broker = Arc::new(ConfinedListReadBroker::new(
        "workspace",
        7,
        workspace.path(),
    ));
    let tool = WorkspaceTreeTool::new();
    for target in ["escape_dir", "escape_dir/nested"] {
        let err = tool
            .execute(
                make_invocation(serde_json::json!({ "path": target }), 7),
                make_ctx(confined_broker.clone()),
            )
            .await
            .expect_err("brokered tree must refuse symlink subpath");
        assert!(
            matches!(err, SdkError::CapabilityDenied(_)),
            "expected CapabilityDenied for `{target}`, got {err:?}"
        );
    }

    for traversal in ["../symlink-outside", "/etc", "a/../b"] {
        let err = tool
            .execute(
                make_invocation(serde_json::json!({ "path": traversal }), 7),
                make_ctx(confined_broker.clone()),
            )
            .await
            .expect_err("traversal path must fail closed");
        assert!(
            matches!(err, SdkError::Contract(_) | SdkError::InvalidArgument(_)),
            "unexpected error for `{traversal}`: {err:?}"
        );
    }

    // Root walk via `ConfinedListReadBroker` also never reveals outside contents.
    let broker_root = tool
        .execute(
            make_invocation(serde_json::json!({}), 7),
            make_ctx(confined_broker),
        )
        .await
        .expect("confined broker root walk must succeed");
    assert!(text_of(&broker_root).contains("inside.rs"));
    assert!(!text_of(&broker_root).contains("top_secret.txt"));
}

#[test]
fn workspace_tree_renders_compact_unicode_ascii_and_cache_stable_startup_prompt() {
    let dir = TempWorkspace::new("render-styles");
    // Fixed UTC timestamp: 2025-01-02 03:04:01 UTC.
    let fixed_ts = UNIX_EPOCH + Duration::from_secs(1_735_787_041);
    write_file_with_mtime(dir.path(), "short.txt", "x", fixed_ts);
    write_file_with_mtime(
        dir.path(),
        "src/much-longer-name.rs",
        "ten bytes!",
        fixed_ts,
    );

    let safe_dir = SafeDir::open(dir.path()).unwrap();

    // 1. Compact + Aligned produces byte-identical output across repeated builds with deterministic UTC timestamps.
    let first = build_workspace_tree(&safe_dir, &WorkspaceTreeConfig::default()).unwrap();
    let second = build_workspace_tree(&safe_dir, &WorkspaceTreeConfig::default()).unwrap();
    assert_eq!(first.rendered, second.rendered);
    assert!(first.rendered.contains("2025-01-02 03:04"));
    assert!(first.rendered.contains("1B"));
    assert!(first.rendered.contains("10B"));
    assert!(!first.rendered.contains("ago"));

    let startup_first = render_startup_workspace_tree(&first);
    let startup_second = render_startup_workspace_tree(&second);
    assert_eq!(startup_first, startup_second);
    assert!(startup_first.starts_with("<workspace-tree>\n"));
    assert!(startup_first.ends_with("</workspace-tree>"));
    assert!(startup_first.contains("newest mtime first; depth ≤ 3"));
    assert!(!startup_first.contains("Some entries were elided"));

    // 2. Unicode style uses box-drawing connectors.
    let unicode = build_workspace_tree(
        &safe_dir,
        &WorkspaceTreeConfig::default().with_render_style(TreeRenderStyle::Unicode),
    )
    .unwrap();
    assert!(unicode.rendered.contains("├── ") || unicode.rendered.contains("└── "));

    // 3. ASCII style + startup wrapper stay strictly 7-bit ASCII (including when truncated).
    let ascii = build_workspace_tree(
        &safe_dir,
        &WorkspaceTreeConfig::default()
            .with_render_style(TreeRenderStyle::Ascii)
            .with_max_depth(1),
    )
    .unwrap();
    assert!(ascii.truncated);
    assert!(
        ascii.rendered.is_ascii(),
        "ASCII tree must be pure ASCII:\n{}",
        ascii.rendered
    );
    assert!(ascii.rendered.contains("|-- ") || ascii.rendered.contains("`-- "));
    assert!(ascii.rendered.contains("[...truncated: max_depth=1...]"));

    let ascii_startup = render_startup_workspace_tree(&ascii);
    assert!(
        ascii_startup.is_ascii(),
        "ASCII startup prompt must be pure ASCII:\n{ascii_startup}"
    );
    assert!(ascii_startup.contains("Some entries were elided"));
    assert!(ascii_startup.contains("`tree`, `glob`, or `read_file`"));

    // 4. Compact metadata and None metadata modes.
    let compact_meta = build_workspace_tree(
        &safe_dir,
        &WorkspaceTreeConfig::default().with_metadata_mode(TreeMetadataMode::Compact),
    )
    .unwrap();
    assert!(
        compact_meta
            .rendered
            .contains("- short.txt 1B 2025-01-02 03:04")
    );

    let no_meta = build_workspace_tree(
        &safe_dir,
        &WorkspaceTreeConfig::default().with_metadata_mode(TreeMetadataMode::None),
    )
    .unwrap();
    assert!(!no_meta.rendered.contains("2025-01-02"));
    assert!(!no_meta.rendered.contains("10B"));

    // 5. Empty rendered tree produces empty startup prompt string.
    let empty_tree = WorkspaceTree {
        rendered: String::new(),
        ..first
    };
    assert_eq!(render_startup_workspace_tree(&empty_tree), "");

    // 6. Byte-size and UTC formatting edge cases.
    assert_eq!(format_byte_size(0), "0B");
    assert_eq!(format_byte_size(1_023), "1023B");
    assert_eq!(format_byte_size(1_024), "1.0KB");
    assert_eq!(format_byte_size(1_536), "1.5KB");
    assert_eq!(format_byte_size(14 * 1_024), "14KB");
    assert_eq!(format_byte_size(2 * 1_024 * 1_024 + 512 * 1_024), "2.5MB");
    assert_eq!(format_byte_size(1_024 * 1_024 * 1_024), "1.0GB");
    assert_eq!(format_unix_ms_utc(0), "1970-01-01 00:00");
    assert_eq!(format_unix_ms_utc(1_709_251_140_000), "2024-02-29 23:59");
    assert_eq!(format_unix_ms_utc(1_735_787_040_000), "2025-01-02 03:04");
}

#[tokio::test]
async fn workspace_tree_tool_brokered_glob_and_stat_ranking_and_list_only_fallback() {
    // 1. Full `fs_glob` + `fs_stat` broker: synthesizes missing parents, propagates mtimes,
    //    applies default ignores, and ranks newest first.
    let mut broker = MockGlobStatBroker::new("workspace", 5);
    broker.add_file("docs/old.md", 100, Some(1_700_000_000_000));
    broker.add_file("src/core/hot.rs", 250, Some(1_735_787_040_000));
    broker.add_dir("target", Some(1_740_000_000_000));
    broker.add_file("target/debug/bin", 999, Some(1_740_000_000_000));
    broker.add_file("node_modules/pkg/index.js", 50, Some(1_740_000_000_000));
    broker.add_file("src/a/b/c/too_deep.rs", 40, Some(1_735_787_040_000));
    let proxy = Arc::new(broker);

    let out = WorkspaceTreeTool::new()
        .execute(
            make_invocation(
                serde_json::json!({
                    "max_depth": 3,
                    "style": "unicode"
                }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("brokered tree must succeed");

    let rendered = text_of(&out);
    assert!(rendered.contains("src/"));
    assert!(rendered.contains("hot.rs"));
    assert!(rendered.contains("docs/"));
    assert!(rendered.contains("─ a/"));
    assert!(rendered.contains("─ b/"));
    assert!(!rendered.contains("─ c/"));
    assert!(!rendered.contains("target/"));
    assert!(!rendered.contains("node_modules"));
    assert!(!rendered.contains("too_deep.rs"));
    assert!(rendered.contains("max_depth=3"));

    // Depth-limited ancestor `src/a/b` must be synthesized and marked `depth_limited`, while
    // `src/a` is synthesized as a non-depth-limited intermediate directory and `src/a/b/c` is absent.
    let entries_json = out.details_json["entries"].as_array().unwrap();
    let dir_a = entries_json
        .iter()
        .find(|entry| entry["path"] == "src/a")
        .expect("src/a must be synthesized");
    assert_eq!(dir_a["kind"], "directory");
    assert_eq!(dir_a["depth_limited"], false);
    let dir_b = entries_json
        .iter()
        .find(|entry| entry["path"] == "src/a/b")
        .expect("src/a/b must be synthesized");
    assert_eq!(dir_b["kind"], "directory");
    assert_eq!(dir_b["depth_limited"], true);
    assert!(
        !entries_json
            .iter()
            .any(|entry| entry["path"] == "src/a/b/c"),
        "depth-4 dir src/a/b/c must not appear at max_depth=3"
    );

    // `src/` must appear before `docs/` due to propagated mtime from `src/core/hot.rs`.
    assert!(rendered.find("src/").unwrap() < rendered.find("docs/").unwrap());
    assert_eq!(out.details_json["ranked_by_mtime"], true);
    assert_eq!(out.details_json["truncated"], true);

    // A file-only glob broker at `max_depth: 2` must still synthesize depth-2 directories (`src/a`,
    // `src/core`) and their `src/` parent rather than returning an empty subtree.
    let depth_two_out = WorkspaceTreeTool::new()
        .execute(
            make_invocation(serde_json::json!({ "max_depth": 2 }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("file-only glob broker at max_depth=2 must succeed");
    let depth_two_entries = depth_two_out.details_json["entries"].as_array().unwrap();
    assert!(
        depth_two_entries
            .iter()
            .any(|entry| entry["path"] == "src/a" && entry["depth_limited"] == true),
        "expected synthesized depth-limited src/a in {depth_two_entries:?}"
    );
    assert!(
        depth_two_entries
            .iter()
            .any(|entry| entry["path"] == "src/core" && entry["depth_limited"] == true),
        "expected synthesized depth-limited src/core in {depth_two_entries:?}"
    );

    // Brokered `fs_glob` rejects `respect_gitignore: false` fail-closed.
    let gitignore_err = WorkspaceTreeTool::new()
        .execute(
            make_invocation(serde_json::json!({ "respect_gitignore": false }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("brokered fs_glob must reject respect_gitignore: false");
    assert!(matches!(gitignore_err, SdkError::InvalidArgument(_)));

    // 2. `build_workspace_tree_via_broker` against a `ConfinedRoot`-backed `fs_list` + `fs_read`
    //    broker (where `fs_glob` is unsupported) honors `.gitignore`, default ignores, and depth.
    let dir = TempWorkspace::new("broker-list-fallback");
    fs::write(dir.path().join(".gitignore"), "*.secret\nignored_sub/\n").unwrap();
    fs::create_dir_all(dir.path().join("src/nested")).unwrap();
    fs::create_dir_all(dir.path().join("ignored_sub")).unwrap();
    fs::create_dir_all(dir.path().join("target/debug")).unwrap();
    fs::write(dir.path().join("src/lib.rs"), "pub fn lib() {}\n").unwrap();
    fs::write(dir.path().join("src/nested/leaf.rs"), "pub fn leaf() {}\n").unwrap();
    fs::write(dir.path().join("token.secret"), "SECRET").unwrap();
    fs::write(dir.path().join("ignored_sub/nope.rs"), "nope").unwrap();
    fs::write(dir.path().join("target/debug/out"), "bin").unwrap();

    let list_broker = Arc::new(ConfinedListReadBroker::new("workspace", 9, dir.path()));
    let req = BrokeredWorkspaceTreeRequest {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        relative_path: RelativeResourcePath::root(),
        lease_epoch: LeaseEpoch::new(9),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    };
    let built = build_workspace_tree_via_broker(
        &make_ctx(list_broker),
        &req,
        &WorkspaceTreeConfig::default().with_max_depth(2),
    )
    .await
    .expect("list-only broker fallback must succeed");

    assert!(built.rendered.contains("src/"));
    assert!(built.rendered.contains("lib.rs"));
    assert!(built.rendered.contains("nested/"));
    assert!(!built.rendered.contains("leaf.rs"));
    assert!(!built.rendered.contains("token.secret"));
    assert!(!built.rendered.contains("ignored_sub"));
    assert!(!built.rendered.contains("target/"));
    assert!(built.truncated);
    assert!(
        built
            .truncation_reasons
            .contains(&TreeTruncationReason::MaxDepth)
    );
}

#[tokio::test]
async fn workspace_tree_tool_enforces_broker_auth_epochs_capabilities_and_no_policy_bypass() {
    let dir = TempWorkspace::new("tree-auth-fence");
    fs::create_dir_all(dir.path().join("a_public/deep")).unwrap();
    fs::create_dir_all(dir.path().join("b_private")).unwrap();
    fs::write(dir.path().join("top.rs"), "pub fn top() {}\n").unwrap();
    fs::write(dir.path().join("a_public/ok.rs"), "pub fn ok() {}\n").unwrap();
    fs::write(
        dir.path().join("a_public/deep/leaf.rs"),
        "pub fn leaf() {}\n",
    )
    .unwrap();
    fs::write(dir.path().join("b_private/secret.rs"), "pub fn sec() {}\n").unwrap();

    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());
    let direct_tool = WorkspaceTreeTool::new().with_direct_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );
    let fallback_tool = WorkspaceTreeTool::new().with_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );

    // 1. Descriptor, conflict footprint, and invocation_capabilities checks.
    let desc = direct_tool.descriptor();
    assert_eq!(desc.tool_id, WORKSPACE_TREE_TOOL_ID);
    assert_eq!(desc.scheduling_class, SchedulingClass::Read);
    assert_eq!(desc.approval_severity, ApprovalSeverity::Low);
    assert_eq!(desc.mount_mode, MountMode::TopLevel);
    assert_eq!(
        desc.conflict_footprint.unwrap().read_resources[0].as_str(),
        DEFAULT_ROOT_HANDLE
    );

    let fp = direct_tool
        .invocation_footprint(&serde_json::json!({}))
        .unwrap();
    assert_eq!(fp.read_resources[0].as_str(), "workspace");
    assert_eq!(fp.write_resources, []);

    let shallow_caps = direct_tool
        .invocation_capabilities(&serde_json::json!({ "max_depth": 1 }))
        .unwrap();
    match &shallow_caps[0] {
        CapabilitySpec::FsRead { constraints, .. } => {
            assert!(constraints.allow_list_dir);
            assert!(!constraints.allow_subdirectories);
        }
        other => panic!("expected FsRead, got {other:?}"),
    }
    let deep_caps = direct_tool
        .invocation_capabilities(&serde_json::json!({ "max_depth": 3 }))
        .unwrap();
    match &deep_caps[0] {
        CapabilitySpec::FsRead { constraints, .. } => {
            assert!(constraints.allow_list_dir);
            assert!(constraints.allow_subdirectories);
        }
        other => panic!("expected FsRead, got {other:?}"),
    }

    // 2. Direct confined root MUST fail closed against `DenyAllHostCapProxy`.
    let deny_proxy = Arc::new(DenyAllHostCapProxy::new("denied-by-host"));
    let denied = direct_tool
        .execute(
            make_invocation_with_epochs(serde_json::json!({}), 5, 2, 3),
            make_ctx(deny_proxy),
        )
        .await
        .expect_err("direct confined root must fail closed against DenyAllHostCapProxy");
    assert!(matches!(denied, SdkError::CapabilityDenied(_)));

    // 3. Both Direct and FallbackWhenUnsupported enforce all three fencing epochs, grants,
    //    sibling directory denial, depth-2 directory denial, and NotFound fail-closed.
    let epoch_proxy = Arc::new(MinimalListOnlyBroker::new("workspace", 5, 2, 3));
    for tool in [&direct_tool, &fallback_tool] {
        for (lease, policy, cap) in [(4, 2, 3), (5, 1, 3), (5, 2, 2)] {
            let err = tool
                .execute(
                    make_invocation_with_epochs(serde_json::json!({}), lease, policy, cap),
                    make_ctx(epoch_proxy.clone()),
                )
                .await
                .expect_err("stale fencing epoch must fail closed");
            assert!(matches!(err, SdkError::StaleEpoch(_)));
        }

        // Denied `allow_list_dir` fails closed.
        let mut no_list = MinimalListOnlyBroker::new("workspace", 5, 2, 3);
        no_list.allow_list_dir = false;
        let err = tool
            .execute(
                make_invocation_with_epochs(serde_json::json!({}), 5, 2, 3),
                make_ctx(Arc::new(no_list)),
            )
            .await
            .expect_err("allow_list_dir=false must fail closed");
        assert!(matches!(err, SdkError::CapabilityDenied(_)));

        // Denied `allow_subdirectories` still permits `max_depth: 1` (never opens subdirs)
        // while failing closed on `max_depth: 3`.
        let mut no_subdirs = MinimalListOnlyBroker::new("workspace", 5, 2, 3);
        no_subdirs.allow_subdirectories = false;
        let no_subdirs = Arc::new(no_subdirs);
        let shallow_ok = tool
            .execute(
                make_invocation_with_epochs(serde_json::json!({ "max_depth": 1 }), 5, 2, 3),
                make_ctx(no_subdirs.clone()),
            )
            .await
            .expect("max_depth=1 must succeed when allow_subdirectories=false");
        assert!(text_of(&shallow_ok).contains("top.rs"));
        assert!(text_of(&shallow_ok).contains("a_public/"));
        assert!(!text_of(&shallow_ok).contains("ok.rs"));

        let err = tool
            .execute(
                make_invocation_with_epochs(serde_json::json!({ "max_depth": 3 }), 5, 2, 3),
                make_ctx(no_subdirs),
            )
            .await
            .expect_err("allow_subdirectories=false must fail closed on depth > 1");
        assert!(matches!(err, SdkError::CapabilityDenied(_)));

        // Denied sibling directory `b_private` fails closed.
        let mut deny_sibling = MinimalListOnlyBroker::new("workspace", 5, 2, 3);
        deny_sibling.denied_dirs.push("b_private".to_owned());
        let err = tool
            .execute(
                make_invocation_with_epochs(serde_json::json!({ "max_depth": 3 }), 5, 2, 3),
                make_ctx(Arc::new(deny_sibling)),
            )
            .await
            .expect_err("denied sibling dir must fail closed");
        assert!(matches!(err, SdkError::CapabilityDenied(_)));

        // Denied depth-2 directory `a_public/deep` fails closed when descending to depth 3.
        let mut deny_deep = MinimalListOnlyBroker::new("workspace", 5, 2, 3);
        deny_deep.denied_dirs.push("a_public/deep".to_owned());
        let err = tool
            .execute(
                make_invocation_with_epochs(serde_json::json!({ "max_depth": 3 }), 5, 2, 3),
                make_ctx(Arc::new(deny_deep)),
            )
            .await
            .expect_err("denied depth-2 dir must fail closed");
        assert!(matches!(err, SdkError::CapabilityDenied(_)));

        // `NotFound` from broker `fs_list` on subdirectory fails closed.
        let mut missing_sub = MinimalListOnlyBroker::new("workspace", 5, 2, 3);
        missing_sub.not_found_dirs.push("a_public".to_owned());
        let err = tool
            .execute(
                make_invocation_with_epochs(serde_json::json!({ "max_depth": 2 }), 5, 2, 3),
                make_ctx(Arc::new(missing_sub)),
            )
            .await
            .expect_err("NotFound from broker fs_list must fail closed");
        assert!(matches!(err, SdkError::NotFound(_)));

        // Restricted `granted_capabilities` on invocation fails closed.
        let mut restricted_inv =
            make_invocation_with_epochs(serde_json::json!({ "max_depth": 2 }), 5, 2, 3);
        restricted_inv.granted_capabilities = vec![CapabilitySpec::FsRead {
            root_handle: ResourceHandleId::new("workspace").unwrap(),
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: false,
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
                make_invocation_with_epochs(serde_json::json!({ "max_depth": 3 }), 5, 2, 3),
                make_ctx(epoch_proxy.clone()),
            )
            .await
            .expect("authorized confined tree must succeed");
        assert!(text_of(&ok).contains("leaf.rs"));
    }

    // 4. `FallbackWhenUnsupported` NEVER bypasses broker `fs_glob` policy denial, even when
    //    `respect_gitignore: false` is supplied.
    let denying_broker = Arc::new(PolicyDenyingGlobBroker::new("workspace", 5));
    for args in [
        serde_json::json!({}),
        serde_json::json!({ "respect_gitignore": false }),
    ] {
        let err = fallback_tool
            .execute(
                make_invocation(args.clone(), 5),
                make_ctx(denying_broker.clone()),
            )
            .await
            .expect_err("broker fs_glob policy denial must never fall back");
        assert!(
            matches!(err, SdkError::CapabilityDenied(ref msg) if msg.contains("fs_glob denied by host policy")),
            "expected broker policy denial for {args}, got {err:?}"
        );
    }
    assert_eq!(
        denying_broker.fs_list_calls.load(Ordering::Relaxed),
        0,
        "denied fs_glob must never invoke fallback fs_list"
    );

    // 5. Invalid arguments and pre-cancelled execution fail closed.
    for bad_args in [
        serde_json::json!({ "max_entries": 0 }),
        serde_json::json!({ "per_dir_limit": 0 }),
        serde_json::json!({ "max_lines": 0 }),
        serde_json::json!({ "max_output_bytes": 0 }),
        serde_json::json!({ "exclude": ["[unclosed"] }),
        serde_json::json!({ "unknown_field": true }),
    ] {
        let err = direct_tool
            .execute(
                make_invocation_with_epochs(bad_args.clone(), 5, 2, 3),
                make_ctx(epoch_proxy.clone()),
            )
            .await
            .expect_err("invalid arguments must fail closed");
        assert!(
            matches!(err, SdkError::InvalidArgument(_)),
            "expected InvalidArgument for {bad_args}, got {err:?}"
        );
    }

    let (cancel_tx, cancel_signal) = CancelSignal::channel();
    cancel_tx.send(true).unwrap();
    let cancelled_ctx = ToolExecutionContext {
        host_caps: epoch_proxy,
        progress: ProgressReporter::noop(LogicalCallId::new(1)),
        cancel: cancel_signal,
        earlier_settled: EarlierSettled::default(),
    };
    let cancelled = direct_tool
        .execute(
            make_invocation_with_epochs(serde_json::json!({}), 5, 2, 3),
            cancelled_ctx,
        )
        .await
        .expect_err("cancelled execution must return Cancelled");
    assert!(matches!(cancelled, SdkError::Cancelled(_)));
}

struct DirtyNameListBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
}

#[async_trait]
impl HostCapProxy for DirtyNameListBroker {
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
        Ok(HostFsListResponse {
            entries: vec![
                HostFsDirEntry {
                    name: "../escape".to_owned(),
                    is_dir: true,
                    byte_size: 0,
                },
                HostFsDirEntry {
                    name: "..".to_owned(),
                    is_dir: true,
                    byte_size: 0,
                },
                HostFsDirEntry {
                    name: "evil\n- forged.rs\u{001b}[31mred".to_owned(),
                    is_dir: false,
                    byte_size: 12,
                },
                HostFsDirEntry {
                    name: "clean.rs".to_owned(),
                    is_dir: false,
                    byte_size: 8,
                },
            ],
            truncated: false,
        })
    }
}

#[tokio::test]
async fn workspace_tree_distinguishes_sort_modes_scopes_nested_gitignore_and_sanitizes_names() {
    // 1. `MtimeDescPropagated` vs `MtimeDescOwn`: `dir_a` has older own mtime (1_000) but newer
    //    child `dir_a/hot.rs` (9_000); `dir_b` has newer own mtime (5_000) and older child (2_000).
    let mut broker = MockGlobStatBroker::new("workspace", 5);
    broker.add_dir("dir_a", Some(1_000));
    broker.add_file("dir_a/hot.rs", 20, Some(9_000));
    broker.add_dir("dir_b", Some(5_000));
    broker.add_file("dir_b/old.rs", 20, Some(2_000));
    let proxy = Arc::new(broker);

    let propagated = WorkspaceTreeTool::new()
        .execute(
            make_invocation(
                serde_json::json!({ "sort_order": "mtime_desc_propagated" }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("propagated sort must succeed");
    assert!(
        text_of(&propagated).find("dir_a/").unwrap() < text_of(&propagated).find("dir_b/").unwrap()
    );

    let own_only = WorkspaceTreeTool::new()
        .execute(
            make_invocation(serde_json::json!({ "sort_order": "mtime_desc_own" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect("own mtime sort must succeed");
    assert!(
        text_of(&own_only).find("dir_b/").unwrap() < text_of(&own_only).find("dir_a/").unwrap()
    );

    // 2. Broker-returned control characters, ANSI escapes, and malformed `../` names are sanitized/dropped.
    let dirty_broker = Arc::new(DirtyNameListBroker {
        allowed_root: ResourceHandleId::new("workspace").unwrap(),
        expected_lease: LeaseEpoch::new(5),
    });
    let sanitized = WorkspaceTreeTool::new()
        .execute(
            make_invocation(serde_json::json!({}), 5),
            make_ctx(dirty_broker),
        )
        .await
        .expect("dirty broker entries must be sanitized cleanly");
    let text = text_of(&sanitized);
    assert!(!text.contains("../escape"));
    assert!(!text.contains('\u{001b}'));
    assert!(text.contains("clean.rs"));
    // Root + `clean.rs` + sanitized `evil` entry = exactly 3 lines (embedded newline cannot forge a 4th line).
    assert_eq!(text.lines().count(), 3, "unexpected lines:\n{text}");

    // 3. Nested `.gitignore` in `fs_list`-only broker fallback stays scoped to its subdirectory,
    //    and scoping `build_workspace_tree_scoped` to a regular file fails closed.
    let dir = TempWorkspace::new("nested-gitignore");
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::create_dir_all(dir.path().join("other")).unwrap();
    fs::write(dir.path().join("src/.gitignore"), "*.tmp\n").unwrap();
    fs::write(dir.path().join("src/keep.rs"), "pub fn k() {}\n").unwrap();
    fs::write(dir.path().join("src/scratch.tmp"), "ignored").unwrap();
    fs::write(dir.path().join("other/scratch.tmp"), "kept outside src").unwrap();

    let list_broker = Arc::new(ConfinedListReadBroker::new("workspace", 3, dir.path()));
    let req = BrokeredWorkspaceTreeRequest {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        relative_path: RelativeResourcePath::root(),
        lease_epoch: LeaseEpoch::new(3),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    };
    let scoped_gitignore = build_workspace_tree_via_broker(
        &make_ctx(list_broker),
        &req,
        &WorkspaceTreeConfig::default(),
    )
    .await
    .expect("nested gitignore list walk must succeed");
    assert!(scoped_gitignore.rendered.contains("keep.rs"));
    let src_node = scoped_gitignore
        .root
        .children
        .iter()
        .find(|node| node.name == "src")
        .unwrap();
    assert!(
        !src_node
            .children
            .iter()
            .any(|node| node.name == "scratch.tmp")
    );
    let other_node = scoped_gitignore
        .root
        .children
        .iter()
        .find(|node| node.name == "other")
        .unwrap();
    assert!(
        other_node
            .children
            .iter()
            .any(|node| node.name == "scratch.tmp")
    );

    let safe_dir = SafeDir::open(dir.path()).unwrap();
    let file_rel = RelativeResourcePath::parse("src/keep.rs").unwrap();
    let file_err =
        build_workspace_tree_scoped(&safe_dir, &file_rel, &WorkspaceTreeConfig::default())
            .expect_err("scoping tree to a regular file must fail closed");
    assert!(matches!(file_err, SdkError::InvalidArgument(_)));
}

/// Strict grant-enforcing broker backed by `ConfinedRoot` that checks every callback against
/// `oms_sdk::fs_grant` and counts `fs_glob` and subdirectory `fs_list` calls.
struct StrictGrantTreeBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    confined_root: ConfinedRoot,
    grants: Vec<CapabilitySpec>,
    glob_calls: AtomicU64,
    subdir_list_calls: AtomicU64,
}

impl StrictGrantTreeBroker {
    fn new(allowed_root: &str, lease: u64, root_path: &Path, grants: Vec<CapabilitySpec>) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(lease),
            confined_root: ConfinedRoot::open(root_path).unwrap(),
            grants,
            glob_calls: AtomicU64::new(0),
            subdir_list_calls: AtomicU64::new(0),
        }
    }

    fn check_epochs(&self, root: &ResourceHandleId, lease: LeaseEpoch) -> Result<(), SdkError> {
        if root != &self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if lease != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        Ok(())
    }
}

#[async_trait]
impl HostCapProxy for StrictGrantTreeBroker {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        self.check_epochs(&req.root_handle, req.lease_epoch)?;
        if !authorize_fs_read(
            &self.grants,
            &req.root_handle,
            &req.relative_path,
            u64::from(req.max_bytes),
        ) {
            return Err(SdkError::CapabilityDenied("fs_read denied by grant".into()));
        }
        let bounded = self
            .confined_root
            .read_file_bounded(req.relative_path.as_str(), req.max_bytes as usize)
            .map_err(ConfinedListReadBroker::map_err)?;
        Ok(HostFsReadResponse {
            content: bounded.bytes,
            eof: !bounded.truncated,
            total_size: bounded.total_size_bytes,
        })
    }

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        self.check_epochs(&req.root_handle, req.lease_epoch)?;
        if !req.relative_path.is_root() {
            self.subdir_list_calls.fetch_add(1, Ordering::Relaxed);
        }
        if !authorize_fs_list(&self.grants, &req.root_handle, &req.relative_path) {
            return Err(SdkError::CapabilityDenied("fs_list denied by grant".into()));
        }
        let page = self
            .confined_root
            .list_dir_page_bounded(req.relative_path.as_str(), req.max_entries as usize)
            .map_err(ConfinedListReadBroker::map_err)?;
        Ok(HostFsListResponse {
            entries: page
                .entries
                .into_iter()
                .map(|entry| HostFsDirEntry {
                    name: entry.name,
                    is_dir: entry.kind == EntryKind::Directory,
                    byte_size: entry.size_bytes.unwrap_or(0),
                })
                .collect(),
            truncated: page.truncated,
        })
    }

    async fn fs_stat(&self, req: HostFsStatRequest) -> Result<HostFsStatResponse, SdkError> {
        self.check_epochs(&req.root_handle, req.lease_epoch)?;
        if !authorize_fs_stat(&self.grants, &req.root_handle, &req.relative_path) {
            return Err(SdkError::CapabilityDenied("fs_stat denied by grant".into()));
        }
        let info = self
            .confined_root
            .stat_entry(req.relative_path.as_str())
            .map_err(ConfinedListReadBroker::map_err)?;
        let kind = match info.kind {
            EntryKind::File => HostFsEntryKind::File,
            EntryKind::Directory => HostFsEntryKind::Directory,
            EntryKind::Symlink => HostFsEntryKind::Symlink,
            EntryKind::Other => HostFsEntryKind::Other,
        };
        Ok(HostFsStatResponse {
            exists: true,
            kind: Some(kind),
            byte_size: info.size_bytes.unwrap_or(0),
            readonly: false,
            modified_unix_ms: Some(1_735_787_040_000),
        })
    }

    async fn fs_glob(&self, req: HostFsGlobRequest) -> Result<HostFsGlobResponse, SdkError> {
        self.check_epochs(&req.root_handle, req.lease_epoch)?;
        self.glob_calls.fetch_add(1, Ordering::Relaxed);
        let recursive = req.pattern.contains("**") || req.pattern.contains('/');
        if !authorize_fs_glob(
            &self.grants,
            &req.root_handle,
            &req.relative_path,
            recursive,
        ) {
            return Err(SdkError::CapabilityDenied("fs_glob denied by grant".into()));
        }
        Ok(HostFsGlobResponse {
            entries: Vec::new(),
            truncated: false,
            skipped_entries: 0,
        })
    }
}

#[tokio::test]
async fn workspace_tree_shallow_brokered_calls_honor_non_recursive_grants_without_glob() {
    let dir = TempWorkspace::new("shallow-grant-alignment");
    fs::create_dir_all(dir.path().join("deep_dir/nested/sub")).unwrap();
    fs::create_dir_all(dir.path().join("empty_dir")).unwrap();
    fs::write(dir.path().join("deep_dir/nested/sub/leaf.rs"), "leaf").unwrap();
    fs::write(dir.path().join("z_top.rs"), "pub fn top() {}\n").unwrap();

    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());
    let broker_only_tool = WorkspaceTreeTool::new();
    let fallback_tool = WorkspaceTreeTool::new().with_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );
    let direct_tool = WorkspaceTreeTool::new().with_direct_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );

    // 1. Both `max_depth: 0` and `max_depth: 1` MUST succeed against the exact capability declared
    //    by `invocation_capabilities` (`allow_subdirectories: false`) with ZERO `fs_glob` calls
    //    and ZERO subdirectory `fs_list` calls across every execution mode.
    for depth in [0_usize, 1] {
        let args = serde_json::json!({ "max_depth": depth });
        let declared_grants = broker_only_tool.invocation_capabilities(&args).unwrap();

        for tool in [&broker_only_tool, &fallback_tool, &direct_tool] {
            let strict_broker = Arc::new(StrictGrantTreeBroker::new(
                "workspace",
                11,
                dir.path(),
                declared_grants.clone(),
            ));
            let mut invocation = make_invocation(args.clone(), 11);
            invocation.granted_capabilities.clone_from(&declared_grants);

            let out = tool
                .execute(invocation, make_ctx(strict_broker.clone()))
                .await
                .expect("shallow tree must succeed under its own declared capabilities");

            assert_eq!(
                strict_broker.glob_calls.load(Ordering::Relaxed),
                0,
                "max_depth={depth} must never trigger recursive fs_glob"
            );
            assert_eq!(
                strict_broker.subdir_list_calls.load(Ordering::Relaxed),
                0,
                "max_depth={depth} must never list subdirectories"
            );
            if depth == 0 {
                assert_eq!(out.details_json["total_entries"], 0);
                assert_eq!(out.details_json["truncated"], true);
            } else {
                let text = text_of(&out);
                assert!(text.contains("z_top.rs"));
                assert!(text.contains("deep_dir/"));
                assert!(text.contains("empty_dir/"));
                assert!(!text.contains("leaf.rs"));
                assert_eq!(out.details_json["truncated"], true);
            }
        }
    }

    // 2. Scoped `max_depth: 1` under `path: "deep_dir"` succeeds under its own declared scoped
    //    non-recursive capability and fails closed under a root-only non-recursive grant.
    let scoped_args = serde_json::json!({ "path": "deep_dir", "max_depth": 1 });
    let scoped_grants = broker_only_tool
        .invocation_capabilities(&scoped_args)
        .unwrap();
    let scoped_broker = Arc::new(StrictGrantTreeBroker::new(
        "workspace",
        11,
        dir.path(),
        scoped_grants.clone(),
    ));
    let mut scoped_inv = make_invocation(scoped_args.clone(), 11);
    scoped_inv.granted_capabilities = scoped_grants;
    let scoped_out = broker_only_tool
        .execute(scoped_inv, make_ctx(scoped_broker.clone()))
        .await
        .expect("scoped max_depth=1 must succeed under declared scoped capability");
    assert_eq!(scoped_broker.glob_calls.load(Ordering::Relaxed), 0);
    assert!(text_of(&scoped_out).contains("nested/"));
    assert!(!text_of(&scoped_out).contains("leaf.rs"));

    // 3. Strictly brokered mode enforces `invocation.granted_capabilities` consistently even when
    //    the underlying proxy does not check invocation grants itself.
    let shallow_root_grant = vec![CapabilitySpec::FsRead {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        subpath: None,
        constraints: FsConstraints {
            max_read_bytes: None,
            allow_list_dir: true,
            allow_subdirectories: false,
            allowed_extensions: Vec::new(),
        },
    }];
    let permissive_proxy = Arc::new(ConfinedListReadBroker::new("workspace", 11, dir.path()));
    for denied_args in [
        serde_json::json!({ "max_depth": 2 }),
        serde_json::json!({ "path": "deep_dir", "max_depth": 1 }),
    ] {
        let mut denied_inv = make_invocation(denied_args.clone(), 11);
        denied_inv
            .granted_capabilities
            .clone_from(&shallow_root_grant);
        let err = broker_only_tool
            .execute(denied_inv, make_ctx(permissive_proxy.clone()))
            .await
            .expect_err("broker-only mode must enforce invocation.granted_capabilities");
        assert!(
            matches!(err, SdkError::CapabilityDenied(_)),
            "expected CapabilityDenied for {denied_args}, got {err:?}"
        );
    }
}

#[tokio::test]
async fn workspace_tree_scoped_safe_dir_traverses_ignored_and_hidden_scopes_and_prunes_excluded_children()
 {
    let dir = TempWorkspace::new("scoped-ignored-hidden");
    // Scope matching DEFAULT_WORKSPACE_TREE_IGNORED_DIRS directly (`build`) and as an ancestor
    // (`packages/dist/app`).
    fs::create_dir_all(dir.path().join("build/sub")).unwrap();
    fs::create_dir_all(dir.path().join("build/target/debug")).unwrap();
    fs::create_dir_all(dir.path().join("build/build")).unwrap();
    fs::write(dir.path().join("build/app.js"), "console.log(1);").unwrap();
    fs::write(dir.path().join("build/sub/mod.js"), "export {};").unwrap();
    fs::write(dir.path().join("build/sub/target"), "regular file").unwrap();
    fs::write(dir.path().join("build/target/debug/bin"), "ignored").unwrap();
    fs::write(dir.path().join("build/build/nested.js"), "ignored").unwrap();
    fs::write(dir.path().join("build/.hidden"), "secret").unwrap();

    fs::create_dir_all(dir.path().join("packages/dist/app/dist")).unwrap();
    fs::write(dir.path().join("packages/dist/app/index.js"), "ok").unwrap();
    fs::write(dir.path().join("packages/dist/app/dist/nested.js"), "no").unwrap();

    // Dot-prefixed scope (`.github/workflows`) with nested hidden entries and ignored dirs.
    fs::create_dir_all(dir.path().join(".github/workflows/.hidden_dir")).unwrap();
    fs::create_dir_all(dir.path().join(".github/workflows/target")).unwrap();
    fs::write(dir.path().join(".github/workflows/ci.yml"), "name: CI\n").unwrap();
    fs::write(dir.path().join(".github/workflows/.secret"), "nope").unwrap();
    fs::write(
        dir.path().join(".github/workflows/.hidden_dir/nope.txt"),
        "nope",
    )
    .unwrap();
    fs::write(dir.path().join(".github/workflows/target/bin"), "nope").unwrap();

    // Non-root scope with >64 caller-excluded files plus a visible file and an excluded subdir.
    fs::create_dir_all(dir.path().join("scoped_excl/excluded_sub")).unwrap();
    for idx in 0..80_u32 {
        fs::write(
            dir.path().join(format!("scoped_excl/noise-{idx:02}.log")),
            "log",
        )
        .unwrap();
    }
    fs::write(dir.path().join("scoped_excl/visible.rs"), "pub fn ok() {}").unwrap();
    fs::write(
        dir.path().join("scoped_excl/excluded_sub/secret.rs"),
        "secret",
    )
    .unwrap();

    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());

    // 1. `build_workspace_tree_scoped` on `build` and `packages/dist/app`.
    let build_tree = build_workspace_tree_scoped(
        &safe_dir,
        &RelativeResourcePath::parse("build").unwrap(),
        &WorkspaceTreeConfig::default(),
    )
    .unwrap();
    assert!(build_tree.rendered.contains("app.js"));
    assert!(build_tree.rendered.contains("mod.js"));
    assert!(build_tree.rendered.contains("- target"));
    assert!(!build_tree.rendered.contains("target/"));
    assert!(!build_tree.rendered.contains("build/"));
    assert!(!build_tree.rendered.contains(".hidden"));

    let dist_tree = build_workspace_tree_scoped(
        &safe_dir,
        &RelativeResourcePath::parse("packages/dist/app").unwrap(),
        &WorkspaceTreeConfig::default(),
    )
    .unwrap();
    assert_eq!(dist_tree.root_label, "packages/dist/app");
    assert!(dist_tree.rendered.contains("index.js"));
    assert!(!dist_tree.rendered.contains("- dist/"));
    assert!(
        !dist_tree
            .root
            .children
            .iter()
            .any(|child| child.name == "dist")
    );
    assert!(!dist_tree.rendered.contains("nested.js"));

    // 2. `build_workspace_tree_scoped` on `.github` and `.github/workflows`.
    let github_tree = build_workspace_tree_scoped(
        &safe_dir,
        &RelativeResourcePath::parse(".github").unwrap(),
        &WorkspaceTreeConfig::default(),
    )
    .unwrap();
    assert!(github_tree.rendered.contains("workflows/"));
    assert!(github_tree.rendered.contains("ci.yml"));
    assert!(!github_tree.rendered.contains(".secret"));
    assert!(!github_tree.rendered.contains(".hidden_dir"));
    assert!(!github_tree.rendered.contains("target/"));

    // 3. `max_depth: 0` probe on `scoped_excl` is NOT starved by 80 caller-excluded `.log` files.
    let probe_cfg = WorkspaceTreeConfig::default()
        .with_max_depth(0)
        .with_exclude_patterns(vec!["*.log".to_owned(), "excluded_sub".to_owned()]);
    let probe_tree = build_workspace_tree_scoped(
        &safe_dir,
        &RelativeResourcePath::parse("scoped_excl").unwrap(),
        &probe_cfg,
    )
    .unwrap();
    assert!(probe_tree.root.depth_limited);
    assert!(probe_tree.truncated);
    assert!(
        probe_tree
            .truncation_reasons
            .contains(&TreeTruncationReason::MaxDepth)
    );

    // 4. `WorkspaceTreeTool::with_direct_confined_root` matches `build_workspace_tree_scoped` AND
    //    never opens or authorizes excluded/hidden subdirectories beneath a non-root scope.
    let direct_tool = WorkspaceTreeTool::new()
        .with_direct_confined_root(ResourceHandleId::new("workspace").unwrap(), safe_dir);

    let mut selective_broker = MinimalListOnlyBroker::new("workspace", 5, 1, 1);
    selective_broker
        .denied_dirs
        .push("scoped_excl/excluded_sub".to_owned());
    selective_broker
        .denied_dirs
        .push(".github/workflows/.hidden_dir".to_owned());
    selective_broker.denied_dirs.push("build/target".to_owned());
    let selective_proxy = Arc::new(selective_broker);

    let local_build = direct_tool
        .execute(
            make_invocation(serde_json::json!({ "path": "build" }), 5),
            make_ctx(selective_proxy.clone()),
        )
        .await
        .expect("direct scoped walk under `build` must succeed without opening build/target");
    assert!(text_of(&local_build).contains("app.js"));
    assert!(!text_of(&local_build).contains("target/"));

    let local_github = direct_tool
        .execute(
            make_invocation(serde_json::json!({ "path": ".github/workflows" }), 5),
            make_ctx(selective_proxy.clone()),
        )
        .await
        .expect(
            "direct scoped walk under `.github/workflows` must succeed without opening .hidden_dir",
        );
    assert!(text_of(&local_github).contains("ci.yml"));
    assert!(!text_of(&local_github).contains(".secret"));
    assert!(!text_of(&local_github).contains(".hidden_dir"));

    let local_excl = direct_tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "path": "scoped_excl",
                    "exclude": ["*.log", "excluded_sub"]
                }),
                5,
            ),
            make_ctx(selective_proxy.clone()),
        )
        .await
        .expect("direct scoped walk must prune excluded_sub before authorizing it");
    assert!(text_of(&local_excl).contains("visible.rs"));
    assert!(!text_of(&local_excl).contains("noise-00.log"));
    assert!(!text_of(&local_excl).contains("excluded_sub"));

    let local_excl_zero = direct_tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "path": "scoped_excl",
                    "max_depth": 0,
                    "exclude": ["*.log", "excluded_sub"]
                }),
                5,
            ),
            make_ctx(selective_proxy),
        )
        .await
        .expect("direct scoped max_depth=0 probe must not be starved by >64 excluded files");
    assert_eq!(local_excl_zero.details_json["truncated"], true);
    assert!(text_of(&local_excl_zero).contains("max_depth=0"));
}

struct ReclassifyingListStatBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
}

#[async_trait]
impl HostCapProxy for ReclassifyingListStatBroker {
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
        Ok(HostFsListResponse {
            entries: vec![
                HostFsDirEntry {
                    name: "link_entry".to_owned(),
                    is_dir: false,
                    byte_size: 42,
                },
                HostFsDirEntry {
                    name: "fifo_entry".to_owned(),
                    is_dir: false,
                    byte_size: 99,
                },
                HostFsDirEntry {
                    name: "real.rs".to_owned(),
                    is_dir: false,
                    byte_size: 128,
                },
            ],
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
        let (kind, byte_size) = match req.relative_path.as_str() {
            "link_entry" => (HostFsEntryKind::Symlink, 42),
            "fifo_entry" => (HostFsEntryKind::Other, 99),
            _ => (HostFsEntryKind::File, 128),
        };
        Ok(HostFsStatResponse {
            exists: true,
            kind: Some(kind),
            byte_size,
            readonly: false,
            modified_unix_ms: Some(1_735_787_040_000),
        })
    }
}

#[tokio::test]
async fn workspace_tree_broker_handles_literal_bang_gitignore_stat_reclassification_and_startup_order_label()
 {
    // 1. Anchored `/!README.md` and double-bang `!!secret.env` in broker `.gitignore` must never
    //    invert all other files.
    let dir = TempWorkspace::new("broker-literal-bang-gitignore");
    fs::write(
        dir.path().join(".gitignore"),
        "/!README.md\n*.env\n!!secret.env\n",
    )
    .unwrap();
    for name in [
        "README.md",
        "!README.md",
        "secret.env",
        "!secret.env",
        "other.env",
        "keep.rs",
    ] {
        fs::write(dir.path().join(name), "content").unwrap();
    }

    let list_broker = Arc::new(ConfinedListReadBroker::new("workspace", 6, dir.path()));
    let req = BrokeredWorkspaceTreeRequest {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        relative_path: RelativeResourcePath::root(),
        lease_epoch: LeaseEpoch::new(6),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    };
    let tree = build_workspace_tree_via_broker(
        &make_ctx(list_broker),
        &req,
        &WorkspaceTreeConfig::default(),
    )
    .await
    .expect("broker gitignore walk must succeed");

    let child_names: Vec<&str> = tree
        .root
        .children
        .iter()
        .map(|node| node.name.as_str())
        .collect();
    assert!(child_names.contains(&"README.md"), "got {child_names:?}");
    assert!(child_names.contains(&"keep.rs"), "got {child_names:?}");
    assert!(child_names.contains(&"!secret.env"), "got {child_names:?}");
    assert!(!child_names.contains(&"!README.md"), "got {child_names:?}");
    assert!(!child_names.contains(&"secret.env"), "got {child_names:?}");
    assert!(!child_names.contains(&"other.env"), "got {child_names:?}");

    // 2. Startup prompt wrapper uses `"lexical order"` when `ranked_by_mtime == false` (list-only
    //    broker without `fs_stat`, or `TreeSortOrder::Lexical`).
    assert!(!tree.ranked_by_mtime);
    let startup_unranked = render_startup_workspace_tree(&tree);
    assert!(startup_unranked.contains("lexical order"));
    assert!(!startup_unranked.contains("newest mtime first"));

    let safe_dir = SafeDir::open(dir.path()).unwrap();
    let lexical_tree = build_workspace_tree(
        &safe_dir,
        &WorkspaceTreeConfig::default().with_sort_order(TreeSortOrder::Lexical),
    )
    .unwrap();
    assert!(!lexical_tree.ranked_by_mtime);
    let startup_lexical = render_startup_workspace_tree(&lexical_tree);
    assert!(startup_lexical.contains("lexical order"));
    assert!(!startup_lexical.contains("newest mtime first"));

    // 3. `fs_stat` reclassification to `Symlink` or `Other` zeros `byte_size`.
    let reclass_broker = Arc::new(ReclassifyingListStatBroker {
        allowed_root: ResourceHandleId::new("workspace").unwrap(),
        expected_lease: LeaseEpoch::new(6),
    });
    let reclass_tree = build_workspace_tree_via_broker(
        &make_ctx(reclass_broker),
        &req,
        &WorkspaceTreeConfig::default().with_max_depth(1),
    )
    .await
    .expect("reclassifying broker must succeed");

    let link_node = reclass_tree
        .root
        .children
        .iter()
        .find(|node| node.name == "link_entry")
        .unwrap();
    assert_eq!(link_node.kind, WorkspaceTreeEntryKind::Symlink);
    assert_eq!(link_node.byte_size, 0);

    let fifo_node = reclass_tree
        .root
        .children
        .iter()
        .find(|node| node.name == "fifo_entry")
        .unwrap();
    assert_eq!(fifo_node.kind, WorkspaceTreeEntryKind::Other);
    assert_eq!(fifo_node.byte_size, 0);

    let file_node = reclass_tree
        .root
        .children
        .iter()
        .find(|node| node.name == "real.rs")
        .unwrap();
    assert_eq!(file_node.kind, WorkspaceTreeEntryKind::File);
    assert_eq!(file_node.byte_size, 128);

    // 4. `max_lines: Some(1)` combined with tight `max_output_bytes` never exceeds 1 line or byte cap.
    let long_subpath = "a".repeat(80);
    fs::create_dir_all(dir.path().join(&long_subpath)).unwrap();
    fs::write(dir.path().join(&long_subpath).join("x.rs"), "x").unwrap();
    let long_rel = RelativeResourcePath::parse(&long_subpath).unwrap();
    let single_line_capped = build_workspace_tree_scoped(
        &safe_dir,
        &long_rel,
        &WorkspaceTreeConfig::default()
            .with_max_lines(Some(1))
            .with_max_output_bytes(50),
    )
    .unwrap();
    assert!(single_line_capped.rendered_bytes <= 50);
    assert_eq!(
        single_line_capped.rendered.len(),
        single_line_capped.rendered_bytes
    );
    assert!(
        single_line_capped.total_lines <= 1,
        "expected <= 1 line, got {}: {:?}",
        single_line_capped.total_lines,
        single_line_capped.rendered
    );
    assert!(single_line_capped.rendered.lines().count() <= 1);
}

/// Real `ConfinedRoot`-backed broker implementing `fs_glob`, `fs_list`, `fs_stat`, and `fs_read`,
/// mirroring production `HostFsBroker::fs_glob` (walks from root with `follow_symlinks: false`,
/// honors `req.include_hidden`, and filters via anchor prefix without statting `req.relative_path`).
struct ConfinedGlobListBroker {
    allowed_root: ResourceHandleId,
    expected_lease: LeaseEpoch,
    confined_root: ConfinedRoot,
    list_calls: AtomicU64,
}

impl ConfinedGlobListBroker {
    fn new(allowed_root: &str, lease: u64, root_path: &Path) -> Self {
        Self {
            allowed_root: ResourceHandleId::new(allowed_root).unwrap(),
            expected_lease: LeaseEpoch::new(lease),
            confined_root: ConfinedRoot::open(root_path).unwrap(),
            list_calls: AtomicU64::new(0),
        }
    }

    fn check_request(&self, root: &ResourceHandleId, lease: LeaseEpoch) -> Result<(), SdkError> {
        if root != &self.allowed_root {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if lease != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        Ok(())
    }

    const fn map_kind(kind: EntryKind) -> HostFsEntryKind {
        match kind {
            EntryKind::File => HostFsEntryKind::File,
            EntryKind::Directory => HostFsEntryKind::Directory,
            EntryKind::Symlink => HostFsEntryKind::Symlink,
            EntryKind::Other => HostFsEntryKind::Other,
        }
    }
}

#[async_trait]
impl HostCapProxy for ConfinedGlobListBroker {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        self.check_request(&req.root_handle, req.lease_epoch)?;
        let bounded = self
            .confined_root
            .read_file_bounded(req.relative_path.as_str(), req.max_bytes as usize)
            .map_err(ConfinedListReadBroker::map_err)?;
        Ok(HostFsReadResponse {
            content: bounded.bytes,
            eof: !bounded.truncated,
            total_size: bounded.total_size_bytes,
        })
    }

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        self.list_calls.fetch_add(1, Ordering::Relaxed);
        self.check_request(&req.root_handle, req.lease_epoch)?;
        let page = self
            .confined_root
            .list_dir_page_bounded(req.relative_path.as_str(), req.max_entries as usize)
            .map_err(ConfinedListReadBroker::map_err)?;
        Ok(HostFsListResponse {
            entries: page
                .entries
                .into_iter()
                .map(|entry| HostFsDirEntry {
                    name: entry.name,
                    is_dir: entry.kind == EntryKind::Directory,
                    byte_size: entry.size_bytes.unwrap_or(0),
                })
                .collect(),
            truncated: page.truncated,
        })
    }

    async fn fs_stat(&self, req: HostFsStatRequest) -> Result<HostFsStatResponse, SdkError> {
        self.check_request(&req.root_handle, req.lease_epoch)?;
        match self.confined_root.stat_entry(req.relative_path.as_str()) {
            Ok(info) => Ok(HostFsStatResponse {
                exists: true,
                kind: Some(Self::map_kind(info.kind)),
                byte_size: info.size_bytes.unwrap_or(0),
                readonly: false,
                modified_unix_ms: Some(1_735_787_040_000),
            }),
            Err(FsSafeError::NotFound { .. }) => Ok(HostFsStatResponse {
                exists: false,
                kind: None,
                byte_size: 0,
                readonly: false,
                modified_unix_ms: None,
            }),
            Err(err) => Err(ConfinedListReadBroker::map_err(err)),
        }
    }

    async fn fs_glob(&self, req: HostFsGlobRequest) -> Result<HostFsGlobResponse, SdkError> {
        self.check_request(&req.root_handle, req.lease_epoch)?;
        let report = self
            .confined_root
            .walk_confined(&WalkConfig {
                max_depth: DEFAULT_WALK_MAX_DEPTH,
                max_entries: 10_000,
                follow_symlinks: false,
                include_hidden: req.include_hidden,
                exclude_patterns: Vec::new(),
                respect_gitignore_names: true,
            })
            .map_err(ConfinedListReadBroker::map_err)?;

        let anchor = req.relative_path.as_str();
        let max_results = req.max_results as usize;
        let mut entries = Vec::new();
        let mut truncated = report.truncated;
        for walk_entry in report.entries {
            let relative_to_anchor = if anchor.is_empty() {
                walk_entry.rel_path.as_str()
            } else {
                let Some(rest) = walk_entry
                    .rel_path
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
            if entries.len() >= max_results {
                truncated = true;
                break;
            }
            let Ok(validated_path) = RelativeResourcePath::parse(&walk_entry.rel_path) else {
                continue;
            };
            entries.push(HostFsGlobEntry {
                relative_path: validated_path,
                kind: Self::map_kind(walk_entry.file_type),
                byte_size: walk_entry.byte_len,
            });
        }
        Ok(HostFsGlobResponse {
            entries,
            truncated,
            skipped_entries: 0,
        })
    }
}

#[tokio::test]
async fn workspace_tree_broker_glob_validates_non_root_scope_targets_fail_closed() {
    let workspace = TempWorkspace::new("glob-scope-validation");
    let outside = TempWorkspace::new("glob-scope-outside");

    fs::create_dir_all(workspace.path().join("src")).unwrap();
    fs::create_dir_all(workspace.path().join("empty_dir")).unwrap();
    fs::write(workspace.path().join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
    fs::create_dir_all(outside.path().join("nested")).unwrap();
    fs::write(outside.path().join("nested/secret.txt"), "TOP_SECRET").unwrap();

    if !is_wine() {
        let escape_dir = workspace.path().join("escape_dir");
        link_dir(outside.path(), &escape_dir);
    }

    let safe_dir = Arc::new(SafeDir::open(workspace.path()).unwrap());
    let glob_broker = Arc::new(ConfinedGlobListBroker::new(
        "workspace",
        7,
        workspace.path(),
    ));
    let broker_tool = WorkspaceTreeTool::new();
    let fallback_tool = WorkspaceTreeTool::new().with_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );

    // Non-root symlink targets and ancestors must fail closed with CapabilityDenied at default depth.
    if !is_wine() {
        for symlink_target in ["escape_dir", "escape_dir/nested"] {
            let req = BrokeredWorkspaceTreeRequest {
                root_handle: ResourceHandleId::new("workspace").unwrap(),
                relative_path: RelativeResourcePath::parse(symlink_target).unwrap(),
                lease_epoch: LeaseEpoch::new(7),
                policy_epoch: PolicyEpoch::initial(),
                capability_epoch: CapabilityEpoch::initial(),
            };
            let via_broker_err = build_workspace_tree_via_broker(
                &make_ctx(glob_broker.clone()),
                &req,
                &WorkspaceTreeConfig::default(),
            )
            .await
            .expect_err("build_workspace_tree_via_broker must refuse symlink target");
            assert!(
                matches!(via_broker_err, SdkError::CapabilityDenied(_)),
                "expected CapabilityDenied for `{symlink_target}`, got {via_broker_err:?}"
            );

            for tool in [&broker_tool, &fallback_tool] {
                let err = tool
                    .execute(
                        make_invocation(serde_json::json!({ "path": symlink_target }), 7),
                        make_ctx(glob_broker.clone()),
                    )
                    .await
                    .expect_err("brokered tree tool must refuse symlink target");
                assert!(
                    matches!(err, SdkError::CapabilityDenied(_)),
                    "expected CapabilityDenied for `{symlink_target}`, got {err:?}"
                );
            }
        }
    }

    // Regular file scope targets must fail closed with InvalidArgument across all glob paths.
    let file_req = BrokeredWorkspaceTreeRequest {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        relative_path: RelativeResourcePath::parse("src/lib.rs").unwrap(),
        lease_epoch: LeaseEpoch::new(7),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    };
    let file_via_broker = build_workspace_tree_via_broker(
        &make_ctx(glob_broker.clone()),
        &file_req,
        &WorkspaceTreeConfig::default(),
    )
    .await
    .expect_err("file target must fail closed");
    assert!(matches!(file_via_broker, SdkError::InvalidArgument(_)));

    for tool in [&broker_tool, &fallback_tool] {
        let err = tool
            .execute(
                make_invocation(serde_json::json!({ "path": "src/lib.rs" }), 7),
                make_ctx(glob_broker.clone()),
            )
            .await
            .expect_err("file target must fail closed");
        assert!(matches!(err, SdkError::InvalidArgument(_)));
    }

    // Nonexistent scope targets must fail closed with NotFound across all glob paths.
    let missing_req = BrokeredWorkspaceTreeRequest {
        root_handle: ResourceHandleId::new("workspace").unwrap(),
        relative_path: RelativeResourcePath::parse("missing/dir").unwrap(),
        lease_epoch: LeaseEpoch::new(7),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    };
    let missing_via_broker = build_workspace_tree_via_broker(
        &make_ctx(glob_broker.clone()),
        &missing_req,
        &WorkspaceTreeConfig::default(),
    )
    .await
    .expect_err("missing target must fail closed");
    assert!(matches!(missing_via_broker, SdkError::NotFound(_)));

    for tool in [&broker_tool, &fallback_tool] {
        let err = tool
            .execute(
                make_invocation(serde_json::json!({ "path": "missing/dir" }), 7),
                make_ctx(glob_broker.clone()),
            )
            .await
            .expect_err("missing target must fail closed");
        assert!(matches!(err, SdkError::NotFound(_)));
    }

    // Valid non-root directories (both populated and empty) succeed across all glob paths.
    for (dir_path, expected_file) in [("src", Some("lib.rs")), ("empty_dir", None)] {
        let valid_req = BrokeredWorkspaceTreeRequest {
            root_handle: ResourceHandleId::new("workspace").unwrap(),
            relative_path: RelativeResourcePath::parse(dir_path).unwrap(),
            lease_epoch: LeaseEpoch::new(7),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        };
        let tree = build_workspace_tree_via_broker(
            &make_ctx(glob_broker.clone()),
            &valid_req,
            &WorkspaceTreeConfig::default(),
        )
        .await
        .expect("valid scoped directory must succeed");
        match expected_file {
            Some(file) => assert!(tree.rendered.contains(file)),
            None => assert_eq!(tree.total_entries, 0),
        }

        for tool in [&broker_tool, &fallback_tool] {
            let out = tool
                .execute(
                    make_invocation(serde_json::json!({ "path": dir_path }), 7),
                    make_ctx(glob_broker.clone()),
                )
                .await
                .expect("valid scoped directory must succeed");
            match expected_file {
                Some(file) => assert!(text_of(&out).contains(file)),
                None => assert_eq!(out.details_json["total_entries"], 0),
            }
        }
    }

    // Denied `fs_glob` and rejected `respect_gitignore: false` must never invoke `fs_list`.
    let denying_broker = Arc::new(PolicyDenyingGlobBroker::new("workspace", 7));
    for tool in [&broker_tool, &fallback_tool] {
        for args in [
            serde_json::json!({ "path": "src" }),
            serde_json::json!({ "path": "src", "respect_gitignore": false }),
        ] {
            let err = tool
                .execute(make_invocation(args, 7), make_ctx(denying_broker.clone()))
                .await
                .expect_err("denied fs_glob must propagate without calling fs_list");
            assert!(matches!(err, SdkError::CapabilityDenied(_)));
        }
    }
    assert_eq!(denying_broker.fs_list_calls.load(Ordering::Relaxed), 0);

    let list_calls_before = glob_broker.list_calls.load(Ordering::Relaxed);
    let gitignore_err = broker_tool
        .execute(
            make_invocation(
                serde_json::json!({ "path": "src", "respect_gitignore": false }),
                7,
            ),
            make_ctx(glob_broker.clone()),
        )
        .await
        .expect_err("respect_gitignore: false on fs_glob broker must fail closed");
    assert!(matches!(gitignore_err, SdkError::InvalidArgument(_)));
    assert_eq!(
        glob_broker.list_calls.load(Ordering::Relaxed),
        list_calls_before,
        "rejected respect_gitignore: false must not issue fs_list"
    );
}

#[tokio::test]
async fn workspace_tree_broker_glob_traverses_hidden_scoped_subpath_and_hides_nested_dotfiles() {
    let workspace = TempWorkspace::new("glob-hidden-scope");
    fs::create_dir_all(workspace.path().join(".github/workflows/.hidden_dir")).unwrap();
    fs::create_dir_all(workspace.path().join(".github/workflows/target")).unwrap();
    fs::create_dir_all(workspace.path().join("src")).unwrap();
    fs::write(workspace.path().join(".github/README.md"), "# CI\n").unwrap();
    fs::write(
        workspace.path().join(".github/workflows/ci.yml"),
        "name: CI\n",
    )
    .unwrap();
    fs::write(workspace.path().join(".github/workflows/.secret"), "nope").unwrap();
    fs::write(
        workspace
            .path()
            .join(".github/workflows/.hidden_dir/nope.txt"),
        "nope",
    )
    .unwrap();
    fs::write(workspace.path().join(".github/workflows/target/bin"), "bin").unwrap();
    fs::write(workspace.path().join("src/lib.rs"), "pub fn lib() {}\n").unwrap();

    let safe_dir = Arc::new(SafeDir::open(workspace.path()).unwrap());
    let confined_broker = Arc::new(ConfinedGlobListBroker::new(
        "workspace",
        8,
        workspace.path(),
    ));
    let mut mock_broker = MockGlobStatBroker::new("workspace", 8);
    mock_broker.add_dir(".github", Some(1_735_787_040_000));
    mock_broker.add_file(".github/README.md", 5, Some(1_735_787_040_000));
    mock_broker.add_dir(".github/workflows", Some(1_735_787_040_000));
    mock_broker.add_file(".github/workflows/ci.yml", 9, Some(1_735_787_040_000));
    mock_broker.add_file(".github/workflows/.secret", 4, Some(1_735_787_040_000));
    mock_broker.add_file(
        ".github/workflows/.hidden_dir/nope.txt",
        4,
        Some(1_735_787_040_000),
    );
    mock_broker.add_dir(".github/workflows/target", Some(1_735_787_040_000));
    mock_broker.add_file(".github/workflows/target/bin", 3, Some(1_735_787_040_000));
    mock_broker.add_file("src/lib.rs", 16, Some(1_735_787_040_000));
    let mock_broker = Arc::new(mock_broker);

    let broker_tool = WorkspaceTreeTool::new();
    let fallback_tool = WorkspaceTreeTool::new().with_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );

    let proxies: Vec<Arc<dyn HostCapProxy>> = vec![confined_broker.clone(), mock_broker];
    for proxy in proxies {
        // Default depth (`max_depth = 3`, `include_hidden = false`) on `.github` returns
        // non-hidden descendants while keeping nested dotfiles and default-ignored dirs hidden.
        let req = BrokeredWorkspaceTreeRequest {
            root_handle: ResourceHandleId::new("workspace").unwrap(),
            relative_path: RelativeResourcePath::parse(".github").unwrap(),
            lease_epoch: LeaseEpoch::new(8),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        };
        let via_broker = build_workspace_tree_via_broker(
            &make_ctx(proxy.clone()),
            &req,
            &WorkspaceTreeConfig::default(),
        )
        .await
        .expect("brokered glob tree on hidden subpath must succeed");
        assert!(via_broker.rendered.contains("README.md"));
        assert!(via_broker.rendered.contains("workflows/"));
        assert!(via_broker.rendered.contains("ci.yml"));
        assert!(!via_broker.rendered.contains(".secret"));
        assert!(!via_broker.rendered.contains(".hidden_dir"));
        assert!(!via_broker.rendered.contains("nope.txt"));
        assert!(!via_broker.rendered.contains("target/"));
        assert!(!via_broker.rendered.contains("lib.rs"));

        for tool in [&broker_tool, &fallback_tool] {
            let out = tool
                .execute(
                    make_invocation(serde_json::json!({ "path": ".github" }), 8),
                    make_ctx(proxy.clone()),
                )
                .await
                .expect("tool glob tree on `.github` must succeed");
            let text = text_of(&out);
            assert!(text.contains("README.md"));
            assert!(text.contains("workflows/"));
            assert!(text.contains("ci.yml"));
            assert!(!text.contains(".secret"));
            assert!(!text.contains(".hidden_dir"));
            assert!(!text.contains("target/"));

            let nested_out = tool
                .execute(
                    make_invocation(serde_json::json!({ "path": ".github/workflows" }), 8),
                    make_ctx(proxy.clone()),
                )
                .await
                .expect("tool glob tree on `.github/workflows` must succeed");
            let nested_text = text_of(&nested_out);
            assert!(nested_text.contains("ci.yml"));
            assert!(!nested_text.contains(".secret"));
            assert!(!nested_text.contains(".hidden_dir"));

            // With `include_hidden: true`, nested dotfiles beneath `.github` become visible.
            let with_hidden = tool
                .execute(
                    make_invocation(
                        serde_json::json!({ "path": ".github", "include_hidden": true }),
                        8,
                    ),
                    make_ctx(proxy.clone()),
                )
                .await
                .expect("tool glob tree on `.github` with include_hidden must succeed");
            let hidden_text = text_of(&with_hidden);
            assert!(hidden_text.contains(".secret"));
            assert!(hidden_text.contains(".hidden_dir/"));

            // Root traversal with `include_hidden: false` still excludes `.github`.
            let root_out = tool
                .execute(
                    make_invocation(serde_json::json!({}), 8),
                    make_ctx(proxy.clone()),
                )
                .await
                .expect("root glob tree must succeed");
            assert!(text_of(&root_out).contains("lib.rs"));
            assert!(!text_of(&root_out).contains(".github"));
        }
    }

    // Matches `SafeDir` and shallow `max_depth: 1` brokered listing on `.github`.
    let safe_github = build_workspace_tree_scoped(
        &safe_dir,
        &RelativeResourcePath::parse(".github").unwrap(),
        &WorkspaceTreeConfig::default(),
    )
    .unwrap();
    let shallow_github = broker_tool
        .execute(
            make_invocation(serde_json::json!({ "path": ".github", "max_depth": 1 }), 8),
            make_ctx(confined_broker),
        )
        .await
        .unwrap();
    assert!(safe_github.rendered.contains("workflows/"));
    assert!(safe_github.rendered.contains("ci.yml"));
    assert!(text_of(&shallow_github).contains("README.md"));
    assert!(text_of(&shallow_github).contains("workflows/"));
}

#[tokio::test]
async fn workspace_tree_exclude_patterns_preserve_dir_only_and_reject_bare_slash_consistently() {
    let workspace = TempWorkspace::new("exclude-parity");

    // Populate identical layouts at workspace root and beneath `pkg/` so every mode sees both
    // regular files and directories matching dir-only, anchored, and nested exclude patterns.
    for prefix in ["", "pkg/"] {
        fs::create_dir_all(workspace.path().join(format!("{prefix}sub/foo"))).unwrap();
        fs::create_dir_all(workspace.path().join(format!("{prefix}bar"))).unwrap();
        fs::create_dir_all(workspace.path().join(format!("{prefix}sub/bar"))).unwrap();
        fs::create_dir_all(workspace.path().join(format!("{prefix}sub/qux"))).unwrap();
        fs::create_dir_all(workspace.path().join(format!("{prefix}other/sub/qux"))).unwrap();

        fs::write(workspace.path().join(format!("{prefix}keep.rs")), "keep").unwrap();
        fs::write(workspace.path().join(format!("{prefix}foo")), "regular foo").unwrap();
        fs::write(
            workspace.path().join(format!("{prefix}sub/foo/inside.rs")),
            "excluded dir child",
        )
        .unwrap();
        fs::write(
            workspace.path().join(format!("{prefix}bar/root_bar.rs")),
            "excluded anchored dir child",
        )
        .unwrap();
        fs::write(
            workspace
                .path()
                .join(format!("{prefix}sub/bar/nested_bar.rs")),
            "kept nested dir child",
        )
        .unwrap();
        fs::write(
            workspace.path().join(format!("{prefix}sub/baz")),
            "regular nested file",
        )
        .unwrap();
        fs::write(
            workspace.path().join(format!("{prefix}sub/qux/skip.rs")),
            "excluded nested dir child",
        )
        .unwrap();
        fs::write(
            workspace
                .path()
                .join(format!("{prefix}other/sub/qux/kept_other.rs")),
            "kept other nested dir child",
        )
        .unwrap();
    }

    // Dedicated directories for `max_depth: 0` probe parity with `exclude: ["foo/"]`.
    fs::create_dir_all(workspace.path().join("probe_only_file")).unwrap();
    fs::write(workspace.path().join("probe_only_file/foo"), "file").unwrap();
    fs::create_dir_all(workspace.path().join("probe_only_dir/foo")).unwrap();
    fs::write(
        workspace.path().join("probe_only_dir/foo/child.rs"),
        "child",
    )
    .unwrap();

    let safe_dir = Arc::new(SafeDir::open(workspace.path()).unwrap());
    let direct_tool = WorkspaceTreeTool::new().with_direct_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );
    let broker_tool = WorkspaceTreeTool::new();
    let glob_broker = Arc::new(ConfinedGlobListBroker::new(
        "workspace",
        9,
        workspace.path(),
    ));
    let list_broker = Arc::new(ConfinedListReadBroker::new(
        "workspace",
        9,
        workspace.path(),
    ));
    let minimal_auth = Arc::new(MinimalListOnlyBroker::new("workspace", 9, 1, 1));

    let excludes = vec![
        "foo/".to_owned(),
        "/bar/".to_owned(),
        "sub/baz/".to_owned(),
        "sub/qux/".to_owned(),
    ];
    let tree_cfg = WorkspaceTreeConfig::default()
        .with_max_depth(4)
        .with_exclude_patterns(excludes.clone());

    let collect_paths = |node: &oms_tool_files::WorkspaceTreeNode| -> Vec<String> {
        fn visit(cur: &oms_tool_files::WorkspaceTreeNode, out: &mut Vec<String>) {
            for child in &cur.children {
                out.push(child.relative_path.clone());
                visit(child, out);
            }
        }
        let mut out = Vec::new();
        visit(node, &mut out);
        out
    };

    let assert_dir_only_paths = |label: &str, paths: &[String]| {
        let has = |expected: &str| paths.iter().any(|path| path == expected);
        assert!(has("keep.rs"), "{label}: missing keep.rs in {paths:?}");
        assert!(
            has("foo"),
            "{label}: regular file `foo` must be kept for `foo/` in {paths:?}"
        );
        assert!(
            !has("sub/foo"),
            "{label}: directory `sub/foo` must be excluded in {paths:?}"
        );
        assert!(
            !has("sub/foo/inside.rs"),
            "{label}: child inside excluded `sub/foo/` must be excluded in {paths:?}"
        );
        assert!(
            !has("bar"),
            "{label}: anchored `/bar/` directory must be excluded in {paths:?}"
        );
        assert!(
            !has("bar/root_bar.rs"),
            "{label}: anchored `/bar/` child must be excluded in {paths:?}"
        );
        assert!(
            has("sub/bar/nested_bar.rs"),
            "{label}: nested `sub/bar/nested_bar.rs` must survive anchored `/bar/` in {paths:?}"
        );
        assert!(
            has("sub/baz"),
            "{label}: regular file `sub/baz` must survive dir-only `sub/baz/` in {paths:?}"
        );
        assert!(
            !has("sub/qux"),
            "{label}: `sub/qux/` directory must be excluded in {paths:?}"
        );
        assert!(
            !has("sub/qux/skip.rs"),
            "{label}: `sub/qux/` child must be excluded in {paths:?}"
        );
        assert!(
            has("other/sub/qux/kept_other.rs"),
            "{label}: `other/sub/qux/kept_other.rs` must survive `sub/qux/` in {paths:?}"
        );
    };

    let details_paths = |out: &oms_contracts::ToolOutput| -> Vec<String> {
        out.details_json["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["path"].as_str().unwrap().to_owned())
            .collect()
    };

    // Root and scoped `SafeDir` direct builders.
    let root_safe = build_workspace_tree(&safe_dir, &tree_cfg).unwrap();
    assert_dir_only_paths("root SafeDir", &collect_paths(&root_safe.root));

    let scoped_safe = build_workspace_tree_scoped(
        &safe_dir,
        &RelativeResourcePath::parse("pkg").unwrap(),
        &tree_cfg,
    )
    .unwrap();
    assert_dir_only_paths("scoped SafeDir", &collect_paths(&scoped_safe.root));

    // Direct `WorkspaceTreeTool`, brokered `fs_glob`, and brokered `fs_list` at root and `pkg`.
    for path_opt in [None, Some("pkg")] {
        let mut args = serde_json::json!({
            "max_depth": 4,
            "exclude": excludes,
        });
        if let Some(scope_path) = path_opt {
            args["path"] = serde_json::json!(scope_path);
        }

        let direct_out = direct_tool
            .execute(
                make_invocation(args.clone(), 9),
                make_ctx(minimal_auth.clone()),
            )
            .await
            .unwrap();
        assert_dir_only_paths("direct tool", &details_paths(&direct_out));

        let glob_out = broker_tool
            .execute(
                make_invocation(args.clone(), 9),
                make_ctx(glob_broker.clone()),
            )
            .await
            .unwrap();
        assert_dir_only_paths("broker fs_glob", &details_paths(&glob_out));

        let list_out = broker_tool
            .execute(make_invocation(args, 9), make_ctx(list_broker.clone()))
            .await
            .unwrap();
        assert_dir_only_paths("broker fs_list", &details_paths(&list_out));
    }

    // File-only glob broker (emitting descendants without explicit directory entries) also
    // excludes descendants beneath `foo/` while keeping regular file `foo`.
    let mut file_only_glob = MockGlobStatBroker::new("workspace", 9);
    file_only_glob.add_file("foo", 11, Some(1_735_787_040_000));
    file_only_glob.add_file("sub/foo/inside.rs", 18, Some(1_735_787_040_000));
    file_only_glob.add_file("keep.rs", 4, Some(1_735_787_040_000));
    let file_only_out = broker_tool
        .execute(
            make_invocation(serde_json::json!({ "exclude": ["foo/"] }), 9),
            make_ctx(Arc::new(file_only_glob)),
        )
        .await
        .unwrap();
    let file_only_paths = details_paths(&file_only_out);
    assert!(file_only_paths.iter().any(|path| path == "foo"));
    assert!(file_only_paths.iter().any(|path| path == "keep.rs"));
    assert!(!file_only_paths.iter().any(|path| path == "sub/foo"));
    assert!(
        !file_only_paths
            .iter()
            .any(|path| path == "sub/foo/inside.rs")
    );

    // `max_depth: 0` probes honor dir-only `foo/` consistently across SafeDir and brokered modes.
    let probe_cfg = WorkspaceTreeConfig::default()
        .with_max_depth(0)
        .with_exclude_patterns(vec!["foo/".to_owned()]);
    let file_probe_safe = build_workspace_tree_scoped(
        &safe_dir,
        &RelativeResourcePath::parse("probe_only_file").unwrap(),
        &probe_cfg,
    )
    .unwrap();
    assert!(file_probe_safe.truncated);
    assert!(
        file_probe_safe
            .truncation_reasons
            .contains(&TreeTruncationReason::MaxDepth)
    );

    let dir_probe_safe = build_workspace_tree_scoped(
        &safe_dir,
        &RelativeResourcePath::parse("probe_only_dir").unwrap(),
        &probe_cfg,
    )
    .unwrap();
    assert!(!dir_probe_safe.truncated);

    let file_probe_broker = broker_tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "path": "probe_only_file",
                    "max_depth": 0,
                    "exclude": ["foo/"]
                }),
                9,
            ),
            make_ctx(list_broker.clone()),
        )
        .await
        .unwrap();
    assert_eq!(file_probe_broker.details_json["truncated"], true);

    let dir_probe_broker = broker_tool
        .execute(
            make_invocation(
                serde_json::json!({
                    "path": "probe_only_dir",
                    "max_depth": 0,
                    "exclude": ["foo/"]
                }),
                9,
            ),
            make_ctx(list_broker.clone()),
        )
        .await
        .unwrap();
    assert_eq!(dir_probe_broker.details_json["truncated"], false);

    // Bare slash and slash-only exclusions fail closed consistently with InvalidArgument in
    // root SafeDir, scoped SafeDir, direct tool, brokered glob, brokered list, and capabilities.
    for bad_pat in ["/", "//", "./", "!/", ".//"] {
        let bad_cfg =
            WorkspaceTreeConfig::default().with_exclude_patterns(vec![bad_pat.to_owned()]);
        assert!(
            matches!(
                build_workspace_tree(&safe_dir, &bad_cfg),
                Err(SdkError::InvalidArgument(_))
            ),
            "root SafeDir must reject `{bad_pat}`"
        );
        assert!(
            matches!(
                build_workspace_tree_scoped(
                    &safe_dir,
                    &RelativeResourcePath::parse("pkg").unwrap(),
                    &bad_cfg,
                ),
                Err(SdkError::InvalidArgument(_))
            ),
            "scoped SafeDir must reject `{bad_pat}`"
        );

        for args in [
            serde_json::json!({ "exclude": [bad_pat] }),
            serde_json::json!({ "path": "pkg", "exclude": [bad_pat] }),
        ] {
            assert!(
                matches!(
                    broker_tool.invocation_capabilities(&args),
                    Err(SdkError::InvalidArgument(_))
                ),
                "invocation_capabilities must reject `{bad_pat}`"
            );
            assert!(
                matches!(
                    direct_tool
                        .execute(
                            make_invocation(args.clone(), 9),
                            make_ctx(minimal_auth.clone())
                        )
                        .await,
                    Err(SdkError::InvalidArgument(_))
                ),
                "direct tool must reject `{bad_pat}`"
            );
            assert!(
                matches!(
                    broker_tool
                        .execute(
                            make_invocation(args.clone(), 9),
                            make_ctx(glob_broker.clone())
                        )
                        .await,
                    Err(SdkError::InvalidArgument(_))
                ),
                "broker glob tool must reject `{bad_pat}`"
            );
            assert!(
                matches!(
                    broker_tool
                        .execute(make_invocation(args, 9), make_ctx(list_broker.clone()))
                        .await,
                    Err(SdkError::InvalidArgument(_))
                ),
                "broker list tool must reject `{bad_pat}`"
            );
        }
    }
}

#[tokio::test]
async fn workspace_tree_broker_list_mode_honors_root_and_ancestor_gitignore_rules_in_subpaths() {
    let dir = TempWorkspace::new("broker-ancestor-gitignore");
    fs::write(
        dir.path().join(".gitignore"),
        "*.log\npkg/secret.txt\nignored_tree/\n",
    )
    .unwrap();
    fs::create_dir_all(dir.path().join("pkg/sub")).unwrap();
    fs::write(dir.path().join("pkg/.gitignore"), "sub/drop.rs\n*.tmp\n").unwrap();
    fs::write(dir.path().join("pkg/keep.rs"), "pub fn keep() {}\n").unwrap();
    fs::write(dir.path().join("pkg/secret.txt"), "top-secret\n").unwrap();
    fs::write(dir.path().join("pkg/app.log"), "noise\n").unwrap();
    fs::write(dir.path().join("pkg/sub/ok.rs"), "pub fn ok() {}\n").unwrap();
    fs::write(dir.path().join("pkg/sub/debug.log"), "noise\n").unwrap();
    fs::write(dir.path().join("pkg/sub/drop.rs"), "dropped\n").unwrap();
    fs::write(dir.path().join("pkg/sub/cache.tmp"), "tmp\n").unwrap();

    fs::create_dir_all(dir.path().join("only_ignored")).unwrap();
    fs::write(dir.path().join("only_ignored/only.log"), "noise\n").unwrap();

    fs::create_dir_all(dir.path().join("ignored_tree")).unwrap();
    fs::write(dir.path().join("ignored_tree/nested.rs"), "ignored\n").unwrap();

    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());
    let direct_tool = WorkspaceTreeTool::new().with_direct_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );
    let broker_tool = WorkspaceTreeTool::new();
    let list_broker = Arc::new(ConfinedListReadBroker::new("workspace", 17, dir.path()));

    // 1. Shallow `max_depth: 1` under `pkg` honors root `.gitignore` (`*.log`, `pkg/secret.txt`).
    let shallow_pkg_args = serde_json::json!({ "path": "pkg", "max_depth": 1 });
    let direct_shallow = direct_tool
        .execute(
            make_invocation(shallow_pkg_args.clone(), 17),
            make_ctx(list_broker.clone()),
        )
        .await
        .unwrap();
    let broker_shallow = broker_tool
        .execute(
            make_invocation(shallow_pkg_args, 17),
            make_ctx(list_broker.clone()),
        )
        .await
        .unwrap();
    for out in [&direct_shallow, &broker_shallow] {
        let text = text_of(out);
        assert!(text.contains("keep.rs"), "expected keep.rs in:\n{text}");
        assert!(text.contains("sub/"), "expected sub/ in:\n{text}");
        assert!(!text.contains("secret.txt"), "secret.txt leaked:\n{text}");
        assert!(!text.contains("app.log"), "app.log leaked:\n{text}");
    }

    // 2. Deep recursive `fs_list` fallback under `pkg/sub` honors BOTH root and `pkg/.gitignore`.
    let sub_args = serde_json::json!({ "path": "pkg/sub", "max_depth": 4 });
    let direct_sub = direct_tool
        .execute(
            make_invocation(sub_args.clone(), 17),
            make_ctx(list_broker.clone()),
        )
        .await
        .unwrap();
    let broker_sub = broker_tool
        .execute(make_invocation(sub_args, 17), make_ctx(list_broker.clone()))
        .await
        .unwrap();
    for out in [&direct_sub, &broker_sub] {
        let text = text_of(out);
        assert!(text.contains("ok.rs"), "expected ok.rs in:\n{text}");
        assert!(!text.contains("debug.log"), "debug.log leaked:\n{text}");
        assert!(!text.contains("drop.rs"), "drop.rs leaked:\n{text}");
        assert!(!text.contains("cache.tmp"), "cache.tmp leaked:\n{text}");
    }

    // 3. `max_depth: 0` on a subdirectory containing only root-gitignored files is NOT truncated.
    let zero_args = serde_json::json!({ "path": "only_ignored", "max_depth": 0 });
    let direct_zero = direct_tool
        .execute(
            make_invocation(zero_args.clone(), 17),
            make_ctx(list_broker.clone()),
        )
        .await
        .unwrap();
    let broker_zero = broker_tool
        .execute(
            make_invocation(zero_args, 17),
            make_ctx(list_broker.clone()),
        )
        .await
        .unwrap();
    assert_eq!(direct_zero.details_json["truncated"], false);
    assert_eq!(broker_zero.details_json["truncated"], false);

    // 4. Targeting a directory ignored by root `.gitignore` yields an empty non-truncated tree.
    let ignored_dir_args = serde_json::json!({ "path": "ignored_tree", "max_depth": 2 });
    let direct_ignored = direct_tool
        .execute(
            make_invocation(ignored_dir_args.clone(), 17),
            make_ctx(list_broker.clone()),
        )
        .await
        .unwrap();
    let broker_ignored = broker_tool
        .execute(make_invocation(ignored_dir_args, 17), make_ctx(list_broker))
        .await
        .unwrap();
    assert_eq!(direct_ignored.details_json["total_entries"], 0);
    assert_eq!(broker_ignored.details_json["total_entries"], 0);
    assert_eq!(direct_ignored.details_json["truncated"], false);
    assert_eq!(broker_ignored.details_json["truncated"], false);
}

#[tokio::test]
async fn workspace_tree_rejects_invalid_glob_ranges_and_nfa_overflow_and_handles_long_scoped_excludes()
 {
    let dir = TempWorkspace::new("glob-parity-validation");
    fs::create_dir_all(dir.path().join("pkg/sub")).unwrap();
    fs::write(dir.path().join("pkg/sub/keep.rs"), "pub fn keep() {}\n").unwrap();
    fs::write(dir.path().join("pkg/sub/other.txt"), "text\n").unwrap();

    let safe_dir = Arc::new(SafeDir::open(dir.path()).unwrap());
    let direct_tool = WorkspaceTreeTool::new().with_direct_confined_root(
        ResourceHandleId::new("workspace").unwrap(),
        Arc::clone(&safe_dir),
    );
    let broker_tool = WorkspaceTreeTool::new();
    let list_broker = Arc::new(ConfinedListReadBroker::new("workspace", 19, dir.path()));

    let over_complex_nfa = "*a".repeat(1640);
    let max_bytes_over_nfa = "a".repeat(4096);
    for bad_pat in [
        "[z-a]",
        "pkg/[9-0].rs",
        over_complex_nfa.as_str(),
        max_bytes_over_nfa.as_str(),
    ] {
        assert!(
            matches!(
                GlobFilterSet::parse(Some(bad_pat), None, None),
                Err(SdkError::InvalidArgument(_))
            ),
            "GlobFilterSet::parse must reject `{}`",
            bad_pat.get(..32).unwrap_or(bad_pat)
        );
        let cfg = WorkspaceTreeConfig::default().with_exclude_patterns(vec![bad_pat.to_owned()]);
        assert!(matches!(
            build_workspace_tree(&safe_dir, &cfg),
            Err(SdkError::InvalidArgument(_))
        ));
        let args = serde_json::json!({ "path": "pkg/sub", "exclude": [bad_pat] });
        assert!(matches!(
            broker_tool.invocation_capabilities(&args),
            Err(SdkError::InvalidArgument(_))
        ));
        assert!(matches!(
            direct_tool
                .execute(
                    make_invocation(args.clone(), 19),
                    make_ctx(list_broker.clone())
                )
                .await,
            Err(SdkError::InvalidArgument(_))
        ));
        assert!(matches!(
            broker_tool
                .execute(make_invocation(args, 19), make_ctx(list_broker.clone()))
                .await,
            Err(SdkError::InvalidArgument(_))
        ));
    }

    // Valid near-4096B exclude pattern whose `/pkg/sub/**/`-prefixed form exceeds 4096 bytes must
    // still succeed consistently in scoped SafeDir, direct tool, and brokered modes.
    let long_valid_exclude = format!("{}.bak", "a".repeat(4084));
    assert!(long_valid_exclude.len() <= 4096);
    let scoped_cfg =
        WorkspaceTreeConfig::default().with_exclude_patterns(vec![long_valid_exclude.clone()]);
    let scoped_tree = build_workspace_tree_scoped(
        &safe_dir,
        &RelativeResourcePath::parse("pkg/sub").unwrap(),
        &scoped_cfg,
    )
    .expect("valid long exclude pattern must succeed under scoped SafeDir");
    assert!(scoped_tree.rendered.contains("keep.rs"));

    let long_args = serde_json::json!({
        "path": "pkg/sub",
        "max_depth": 2,
        "exclude": [long_valid_exclude]
    });
    let direct_out = direct_tool
        .execute(
            make_invocation(long_args.clone(), 19),
            make_ctx(list_broker.clone()),
        )
        .await
        .expect("direct tool must accept valid long exclude pattern under subpath");
    let broker_out = broker_tool
        .execute(make_invocation(long_args, 19), make_ctx(list_broker))
        .await
        .expect("broker tool must accept valid long exclude pattern under subpath");
    assert!(text_of(&direct_out).contains("keep.rs"));
    assert!(text_of(&broker_out).contains("keep.rs"));
}
