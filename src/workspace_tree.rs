//! Confined recursive mtime-sorted workspace tree builder (`WorkspaceTree`).
//!
//! Traverses workspace roots strictly through [`oms_platform_fs_safe::SafeDir`] (`walk_confined`,
//! never following symlinks, `R13` / `CS-85`) or via [`oms_sdk::HostCapProxy`] callbacks
//! (see [`crate::build_workspace_tree_via_broker`]).
//!
//! Features:
//! - Modification-time-descending prioritization with bottom-up directory mtime propagation so
//!   recently edited files surface first even inside nested directories.
//! - Honors `.gitignore` files and default non-source directory exclusions (`target`,
//!   `node_modules`, `.git`, `dist`, `build`, `.venv`, caches, `.DS_Store`).
//! - Enforces explicit resource bounds (`CS-37`) on depth, total entries, per-directory child
//!   count, rendered lines, and rendered UTF-8 output bytes.

use std::collections::BTreeSet;

use oms_contracts::RelativeResourcePath;
use oms_platform_fs_safe::{
    DEFAULT_WALK_MAX_DEPTH, EntryKind, SafeDir, WalkConfig, WalkLimitReason, walk_confined,
};
use oms_sdk::{HostFsEntryKind, SdkError};
use serde::{Deserialize, Serialize};

use crate::{
    glob::map_fs_safe_error,
    glob_filter::{GlobFilterSet, ancestor_sibling_exclusions, strip_scope_prefix},
    workspace_tree_assemble::assemble_workspace_tree,
};

/// Canonical tool identifier for [`crate::WorkspaceTreeTool`].
pub const WORKSPACE_TREE_TOOL_ID: &str = "tree";

/// Default maximum directory depth beneath the scan root (`3`).
pub const DEFAULT_WORKSPACE_TREE_MAX_DEPTH: usize = 3;

/// Hard upper bound on directory depth for [`WorkspaceTreeConfig`] (`CS-37`).
pub const MAX_WORKSPACE_TREE_DEPTH_CAP: usize = 16;

/// Default maximum total entries retained in an assembled [`WorkspaceTree`] (`256`).
pub const DEFAULT_WORKSPACE_TREE_MAX_ENTRIES: usize = 256;

/// Hard upper bound on retained entries in a single [`WorkspaceTree`] (`CS-37`).
pub const MAX_WORKSPACE_TREE_ENTRIES_CAP: usize = 4_096;

/// Default maximum children displayed per directory before eliding middle entries (`12`).
pub const DEFAULT_WORKSPACE_TREE_PER_DIR_LIMIT: usize = 12;

/// Hard upper bound on per-directory child display limit (`CS-37`).
pub const MAX_WORKSPACE_TREE_PER_DIR_LIMIT_CAP: usize = 256;

/// Default maximum rendered lines for startup context (`120`).
pub const DEFAULT_WORKSPACE_TREE_MAX_LINES: usize = 120;

/// Hard upper bound on rendered lines (`CS-37`).
pub const MAX_WORKSPACE_TREE_LINES_CAP: usize = 2_000;

/// Default maximum rendered UTF-8 output bytes (`16 KiB`, `CS-37`).
pub const DEFAULT_WORKSPACE_TREE_MAX_OUTPUT_BYTES: usize = 16 * 1024;

/// Hard upper bound on rendered UTF-8 output bytes (`256 KiB`, `CS-37`).
pub const MAX_WORKSPACE_TREE_OUTPUT_BYTES_CAP: usize = 256 * 1024;

/// Internal upper bound on raw entries scanned during confined walks before ranking (`CS-37`).
pub(crate) const MAX_TREE_WALK_SCAN_ENTRIES: usize = 10_000;

/// Default non-source directory names pruned when [`WorkspaceTreeConfig::use_default_ignores`]
/// is `true`. Regular files with these names are preserved.
pub const DEFAULT_WORKSPACE_TREE_IGNORED_DIRS: &[&str] = &[
    "node_modules",
    ".git",
    ".next",
    "dist",
    "build",
    "target",
    ".venv",
    ".cache",
    ".turbo",
    ".parcel-cache",
    "coverage",
];

/// Visual connector style for rendered workspace trees.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeRenderStyle {
    /// Compact dash-indented list (`  - name/`), matching startup workspace tree prompts.
    #[default]
    Compact,
    /// Unicode box-drawing connectors (`├── `, `└── `, `│   `).
    Unicode,
    /// Pure 7-bit ASCII connectors (`|-- `, `` `-- ``, `|   `).
    Ascii,
}

/// Metadata column layout for rendered workspace trees.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeMetadataMode {
    /// Column-aligned size and deterministic UTC `YYYY-MM-DD HH:MM` timestamps.
    #[default]
    Aligned,
    /// Single-space separated size and deterministic UTC `YYYY-MM-DD HH:MM` timestamps.
    Compact,
    /// Names and connectors only (no size or timestamp columns).
    None,
}

/// Ordering policy for sibling entries within each directory of a [`WorkspaceTree`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeSortOrder {
    /// Modification time descending (newest first), propagating newest descendant mtime upward
    /// to parent directories so recently edited nested files surface first.
    #[default]
    MtimeDescPropagated,
    /// Modification time descending using each entry's own mtime without child propagation.
    MtimeDescOwn,
    /// Deterministic lexicographical order by entry name ascending.
    Lexical,
}

/// Entry classification inside a [`WorkspaceTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceTreeEntryKind {
    /// Regular file.
    File,
    /// Directory.
    Directory,
    /// Symbolic link (never followed or descended into).
    Symlink,
    /// Other OS-specific special entry (FIFO, socket, device).
    Other,
}

impl WorkspaceTreeEntryKind {
    pub(crate) const fn from_walk_kind(kind: EntryKind) -> Self {
        match kind {
            EntryKind::File => Self::File,
            EntryKind::Directory => Self::Directory,
            EntryKind::Symlink => Self::Symlink,
            EntryKind::Other => Self::Other,
        }
    }

    pub(crate) const fn from_host_kind(kind: HostFsEntryKind) -> Self {
        match kind {
            HostFsEntryKind::File => Self::File,
            HostFsEntryKind::Directory => Self::Directory,
            HostFsEntryKind::Symlink => Self::Symlink,
            HostFsEntryKind::Other => Self::Other,
        }
    }
}

/// Reason a [`WorkspaceTree`] omitted entries or rendered lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeTruncationReason {
    /// One or more directories reached `max_depth` and were not descended into.
    MaxDepth,
    /// Total entries exceeded `max_entries` or internal walk bounds.
    MaxEntries,
    /// One or more directories exceeded `per_dir_limit`.
    PerDirLimit,
    /// Rendered line count exceeded `max_lines`.
    MaxLines,
    /// Rendered UTF-8 byte length exceeded `max_output_bytes`.
    MaxOutputBytes,
    /// Underlying host broker reported partial enumeration.
    BrokerTruncated,
}

/// Configuration controlling confined recursive [`WorkspaceTree`] construction and rendering
/// (`CS-37`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceTreeConfig {
    /// Maximum directory depth beneath the scan root (`0` = root only, `1` = immediate children;
    /// default: `3`, capped at [`MAX_WORKSPACE_TREE_DEPTH_CAP`]).
    pub max_depth: usize,
    /// Maximum total non-root entries retained in the assembled tree (default: `256`, capped at
    /// [`MAX_WORKSPACE_TREE_ENTRIES_CAP`]).
    pub max_entries: usize,
    /// Optional maximum children shown per directory before eliding middle entries while
    /// preserving the newest and oldest entries (default: `Some(12)`).
    pub per_dir_limit: Option<usize>,
    /// Optional hard line cap on rendered text (default: `Some(120)`).
    pub max_lines: Option<usize>,
    /// Hard UTF-8 byte cap on rendered text (default: `16_384`, capped at
    /// [`MAX_WORKSPACE_TREE_OUTPUT_BYTES_CAP`]).
    pub max_output_bytes: usize,
    /// Include dot-prefixed hidden files and directories (default: `false`).
    pub include_hidden: bool,
    /// Respect `.gitignore` files and skip `.git` directories (default: `true`).
    pub respect_gitignore: bool,
    /// Prune [`DEFAULT_WORKSPACE_TREE_IGNORED_DIRS`] (`target`, `node_modules`, `.git`, `dist`,
    /// `build`, `.venv`, caches) and `.DS_Store` (default: `true`).
    pub use_default_ignores: bool,
    /// Additional caller-supplied exclusion glob patterns (with or without leading `!`).
    pub exclude_patterns: Vec<String>,
    /// Connector rendering style (`Compact`, `Unicode`, or `Ascii`; default: `Compact`).
    pub render_style: TreeRenderStyle,
    /// Metadata column rendering mode (`Aligned`, `Compact`, or `None`; default: `Aligned`).
    pub metadata_mode: TreeMetadataMode,
    /// Sibling sort order (default: [`TreeSortOrder::MtimeDescPropagated`]).
    pub sort_order: TreeSortOrder,
}

impl Default for WorkspaceTreeConfig {
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_WORKSPACE_TREE_MAX_DEPTH,
            max_entries: DEFAULT_WORKSPACE_TREE_MAX_ENTRIES,
            per_dir_limit: Some(DEFAULT_WORKSPACE_TREE_PER_DIR_LIMIT),
            max_lines: Some(DEFAULT_WORKSPACE_TREE_MAX_LINES),
            max_output_bytes: DEFAULT_WORKSPACE_TREE_MAX_OUTPUT_BYTES,
            include_hidden: false,
            respect_gitignore: true,
            use_default_ignores: true,
            exclude_patterns: Vec::new(),
            render_style: TreeRenderStyle::Compact,
            metadata_mode: TreeMetadataMode::Aligned,
            sort_order: TreeSortOrder::MtimeDescPropagated,
        }
    }
}

impl WorkspaceTreeConfig {
    /// Set maximum traversal depth beneath the scan root.
    pub const fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Set maximum total entries retained in the assembled tree.
    pub const fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.max_entries = max_entries;
        self
    }

    /// Set or disable the per-directory child limit.
    pub const fn with_per_dir_limit(mut self, per_dir_limit: Option<usize>) -> Self {
        self.per_dir_limit = per_dir_limit;
        self
    }

    /// Set or disable the rendered line cap.
    pub const fn with_max_lines(mut self, max_lines: Option<usize>) -> Self {
        self.max_lines = max_lines;
        self
    }

    /// Set the hard rendered UTF-8 byte cap (`CS-37`).
    pub const fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = max_output_bytes;
        self
    }

    /// Control whether dot-prefixed hidden entries are included.
    pub const fn with_include_hidden(mut self, include_hidden: bool) -> Self {
        self.include_hidden = include_hidden;
        self
    }

    /// Control whether `.gitignore` files and `.git` exclusions are enforced.
    pub const fn with_respect_gitignore(mut self, respect_gitignore: bool) -> Self {
        self.respect_gitignore = respect_gitignore;
        self
    }

    /// Control whether [`DEFAULT_WORKSPACE_TREE_IGNORED_DIRS`] and `.DS_Store` are pruned.
    pub const fn with_default_ignores(mut self, use_default_ignores: bool) -> Self {
        self.use_default_ignores = use_default_ignores;
        self
    }

    /// Set additional exclusion glob patterns.
    pub fn with_exclude_patterns(mut self, exclude_patterns: Vec<String>) -> Self {
        self.exclude_patterns = exclude_patterns;
        self
    }

    /// Set tree connector rendering style.
    pub const fn with_render_style(mut self, render_style: TreeRenderStyle) -> Self {
        self.render_style = render_style;
        self
    }

    /// Set metadata column rendering mode.
    pub const fn with_metadata_mode(mut self, metadata_mode: TreeMetadataMode) -> Self {
        self.metadata_mode = metadata_mode;
        self
    }

    /// Set sibling sort order.
    pub const fn with_sort_order(mut self, sort_order: TreeSortOrder) -> Self {
        self.sort_order = sort_order;
        self
    }
}

/// Validated, clamped runtime copy of [`WorkspaceTreeConfig`].
#[derive(Debug, Clone)]
pub(crate) struct ValidatedTreeConfig {
    pub(crate) max_depth: usize,
    pub(crate) max_entries: usize,
    pub(crate) per_dir_limit: Option<usize>,
    pub(crate) max_lines: Option<usize>,
    pub(crate) max_output_bytes: usize,
    pub(crate) include_hidden: bool,
    pub(crate) respect_gitignore: bool,
    pub(crate) use_default_ignores: bool,
    pub(crate) exclude_filter: GlobFilterSet,
    pub(crate) render_style: TreeRenderStyle,
    pub(crate) metadata_mode: TreeMetadataMode,
    pub(crate) sort_order: TreeSortOrder,
}

impl ValidatedTreeConfig {
    pub(crate) fn from_config(config: &WorkspaceTreeConfig) -> Result<Self, SdkError> {
        if config.max_entries == 0 {
            return Err(SdkError::InvalidArgument(
                "workspace tree `max_entries` must be >= 1".into(),
            ));
        }
        if config.max_output_bytes == 0 {
            return Err(SdkError::InvalidArgument(
                "workspace tree `max_output_bytes` must be >= 1".into(),
            ));
        }
        if config.per_dir_limit == Some(0) {
            return Err(SdkError::InvalidArgument(
                "workspace tree `per_dir_limit` must be >= 1 when set".into(),
            ));
        }
        if config.max_lines == Some(0) {
            return Err(SdkError::InvalidArgument(
                "workspace tree `max_lines` must be >= 1 when set".into(),
            ));
        }
        let exclude_filter =
            GlobFilterSet::parse(None, None, Some(config.exclude_patterns.as_slice()))?;

        Ok(Self {
            max_depth: config.max_depth.min(MAX_WORKSPACE_TREE_DEPTH_CAP),
            max_entries: config.max_entries.min(MAX_WORKSPACE_TREE_ENTRIES_CAP),
            per_dir_limit: config
                .per_dir_limit
                .map(|limit| limit.min(MAX_WORKSPACE_TREE_PER_DIR_LIMIT_CAP)),
            max_lines: config
                .max_lines
                .map(|limit| limit.min(MAX_WORKSPACE_TREE_LINES_CAP)),
            max_output_bytes: config
                .max_output_bytes
                .min(MAX_WORKSPACE_TREE_OUTPUT_BYTES_CAP),
            include_hidden: config.include_hidden,
            respect_gitignore: config.respect_gitignore,
            use_default_ignores: config.use_default_ignores,
            exclude_filter,
            render_style: config.render_style,
            metadata_mode: config.metadata_mode,
            sort_order: config.sort_order,
        })
    }

    /// Build `WalkConfig::exclude_patterns` combining default directory ignores and root-scoped
    /// caller exclusions.
    pub(crate) fn walk_exclude_patterns(&self, scope_is_root: bool) -> Vec<String> {
        let mut patterns = Vec::new();
        if self.use_default_ignores {
            for dir_name in DEFAULT_WORKSPACE_TREE_IGNORED_DIRS {
                patterns.push(format!("{dir_name}/"));
            }
            patterns.push(".DS_Store".to_owned());
        }
        if scope_is_root {
            patterns.extend(self.exclude_filter.walk_exclude_patterns());
        }
        patterns
    }

    /// Returns `true` when `rel_under_scope` should be pruned by default ignores or user
    /// exclusions (used in brokered walks and non-root scoped walks).
    pub(crate) fn is_excluded(&self, rel_under_scope: &str, kind: WorkspaceTreeEntryKind) -> bool {
        if self.use_default_ignores && is_default_ignored_path(rel_under_scope, kind) {
            return true;
        }
        !self.exclude_filter.matches(rel_under_scope)
    }
}

/// Returns `true` when `rel_path` matches a default ignored directory (or lies beneath one) or is
/// a `.DS_Store` metadata file. Regular files bearing an ignored directory name are preserved.
pub(crate) fn is_default_ignored_path(rel_path: &str, kind: WorkspaceTreeEntryKind) -> bool {
    let mut segments = rel_path.split('/').filter(|seg| !seg.is_empty()).peekable();
    while let Some(segment) = segments.next() {
        if segment == ".DS_Store" {
            return true;
        }
        let is_final = segments.peek().is_none();
        if DEFAULT_WORKSPACE_TREE_IGNORED_DIRS.contains(&segment)
            && (!is_final || kind == WorkspaceTreeEntryKind::Directory)
        {
            return true;
        }
    }
    false
}

/// Single node in a confined recursive [`WorkspaceTree`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceTreeNode {
    /// Entry basename (`"."` or scope label for root).
    pub name: String,
    /// Forward-slash relative path beneath the scan root (`""` for root).
    pub relative_path: String,
    /// Entry classification without dereferencing symlinks.
    pub kind: WorkspaceTreeEntryKind,
    /// Regular file byte size (`0` for non-files).
    pub byte_size: u64,
    /// Effective modification timestamp in Unix milliseconds, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_unix_ms: Option<u64>,
    /// Depth beneath the scan root (`0` for root, `1` for immediate children).
    pub depth: usize,
    /// Retained child nodes ordered according to [`WorkspaceTreeConfig::sort_order`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<Self>,
    /// Number of direct children omitted from this directory by `per_dir_limit` or `max_entries`.
    #[serde(default)]
    pub omitted_children: usize,
    /// `true` when this directory reached `max_depth` and was not descended into.
    #[serde(default)]
    pub depth_limited: bool,
    /// Internal rendering hint: `true` when `children.last()` is the preserved oldest entry placed
    /// after an inline `… N more` marker.
    #[serde(skip)]
    pub(crate) has_preserved_oldest: bool,
}

/// Confined, mtime-prioritized recursive workspace tree result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceTree {
    /// Display label of the scanned root (`"."` for workspace root, or relative subpath).
    pub root_label: String,
    /// Effective maximum depth used for this build.
    pub max_depth: usize,
    /// Connector style used for [`Self::rendered`].
    pub render_style: TreeRenderStyle,
    /// Hierarchical root node of the assembled tree.
    pub root: WorkspaceTreeNode,
    /// Rendered bounded tree string ready for tool output or system prompts.
    pub rendered: String,
    /// Number of non-root entries retained in [`Self::root`].
    pub total_entries: usize,
    /// Number of non-root entries discovered within depth bounds before tree caps were applied.
    pub discovered_entries: usize,
    /// Number of rendered lines in [`Self::rendered`].
    pub total_lines: usize,
    /// UTF-8 byte length of [`Self::rendered`].
    pub rendered_bytes: usize,
    /// `true` when any bound omitted entries, directories, lines, or bytes.
    pub truncated: bool,
    /// Ordered, deduplicated reasons why truncation occurred.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub truncation_reasons: Vec<TreeTruncationReason>,
    /// `true` when modification-time metadata was available for recency sorting.
    pub ranked_by_mtime: bool,
}

/// Raw discovered entry passed into [`assemble_workspace_tree`].
#[derive(Debug, Clone)]
pub(crate) struct RawTreeEntry {
    pub(crate) rel_path: String,
    pub(crate) kind: WorkspaceTreeEntryKind,
    pub(crate) byte_size: u64,
    pub(crate) modified_unix_ms: Option<u64>,
}

/// Collection of raw walk or broker results ready for mtime ranking and rendering.
pub(crate) struct RawTreeInput {
    pub(crate) root_label: String,
    pub(crate) entries: Vec<RawTreeEntry>,
    pub(crate) walk_hit_max_depth: bool,
    pub(crate) walk_hit_max_entries: bool,
    pub(crate) broker_truncated: bool,
    pub(crate) depth_limited_dirs: BTreeSet<String>,
}

/// Build a confined, mtime-prioritized recursive [`WorkspaceTree`] rooted at `safe_dir`.
///
/// Uses [`oms_platform_fs_safe::walk_confined`] strictly relative to the open directory handle
/// without ever following symlinks (`R13`, `CS-85`).
pub fn build_workspace_tree(
    safe_dir: &SafeDir,
    config: &WorkspaceTreeConfig,
) -> Result<WorkspaceTree, SdkError> {
    build_workspace_tree_scoped(safe_dir, &RelativeResourcePath::root(), config)
}

/// Build a confined, mtime-prioritized recursive [`WorkspaceTree`] rooted at `subpath` beneath
/// `safe_dir`.
///
/// Refuses symlink targets, symlink ancestors, path traversal, and non-directory targets
/// fail-closed (`R13`, `CS-34`, `CS-85`).
pub fn build_workspace_tree_scoped(
    safe_dir: &SafeDir,
    subpath: &RelativeResourcePath,
    config: &WorkspaceTreeConfig,
) -> Result<WorkspaceTree, SdkError> {
    let validated = ValidatedTreeConfig::from_config(config)?;
    validate_safe_dir_scope(safe_dir, subpath)?;

    let scope_depth = if subpath.is_root() {
        0
    } else {
        subpath.segments().count()
    };
    let root_label = if subpath.is_root() {
        ".".to_owned()
    } else {
        subpath.as_str().to_owned()
    };

    let mut walk_excludes = ancestor_sibling_exclusions(safe_dir, subpath);
    walk_excludes.extend(validated.walk_exclude_patterns(subpath.is_root()));

    if validated.max_depth == 0 {
        let probe_depth = scope_depth.saturating_add(1).min(DEFAULT_WALK_MAX_DEPTH);
        let probe_report = walk_confined(
            safe_dir,
            &WalkConfig {
                max_depth: probe_depth,
                max_entries: 64,
                follow_symlinks: false,
                include_hidden: validated.include_hidden,
                exclude_patterns: walk_excludes,
                respect_gitignore_names: validated.respect_gitignore,
            },
        )
        .map_err(map_fs_safe_error)?;

        let has_visible_children = probe_report.entries.iter().any(|entry| {
            let Some(rel) = strip_scope_prefix(subpath, &entry.rel_path) else {
                return false;
            };
            let kind = WorkspaceTreeEntryKind::from_walk_kind(entry.file_type);
            !validated.is_excluded(rel, kind)
        });
        return Ok(assemble_workspace_tree(
            RawTreeInput {
                root_label,
                entries: Vec::new(),
                walk_hit_max_depth: has_visible_children,
                walk_hit_max_entries: false,
                broker_truncated: false,
                depth_limited_dirs: BTreeSet::new(),
            },
            &validated,
        ));
    }

    let walk_max_depth = scope_depth
        .saturating_add(validated.max_depth)
        .min(DEFAULT_WALK_MAX_DEPTH);
    let report = walk_confined(
        safe_dir,
        &WalkConfig {
            max_depth: walk_max_depth,
            max_entries: MAX_TREE_WALK_SCAN_ENTRIES,
            follow_symlinks: false,
            include_hidden: validated.include_hidden,
            exclude_patterns: walk_excludes,
            respect_gitignore_names: validated.respect_gitignore,
        },
    )
    .map_err(map_fs_safe_error)?;

    let raw_input = raw_input_from_walk_report(&report, subpath, root_label, &validated);
    Ok(assemble_workspace_tree(raw_input, &validated))
}

/// Validate that a non-root `subpath` inside `safe_dir` exists, is not a symlink (nor traverses
/// one), and is a directory (`R13`, `CS-34`, `CS-85`).
pub(crate) fn validate_safe_dir_scope(
    safe_dir: &SafeDir,
    subpath: &RelativeResourcePath,
) -> Result<(), SdkError> {
    if subpath.is_root() {
        return Ok(());
    }
    let info = safe_dir
        .stat_entry(subpath.as_str())
        .map_err(map_fs_safe_error)?;
    match info.kind {
        EntryKind::Directory => Ok(()),
        EntryKind::Symlink => Err(SdkError::CapabilityDenied(format!(
            "symlink traversal refused for workspace tree path `{}`",
            subpath.as_str()
        ))),
        EntryKind::File | EntryKind::Other => Err(SdkError::InvalidArgument(format!(
            "workspace tree path `{}` is not a directory",
            subpath.as_str()
        ))),
    }
}

/// Convert a [`oms_platform_fs_safe::WalkReport`] into [`RawTreeInput`] scoped to `subpath`.
pub(crate) fn raw_input_from_walk_report(
    report: &oms_platform_fs_safe::WalkReport,
    subpath: &RelativeResourcePath,
    root_label: String,
    validated: &ValidatedTreeConfig,
) -> RawTreeInput {
    let mut entries = Vec::with_capacity(report.entries.len());
    let mut has_dir_at_max_depth = false;

    for walk_entry in &report.entries {
        let Some(rel_under_scope) = strip_scope_prefix(subpath, &walk_entry.rel_path) else {
            continue;
        };
        let kind = WorkspaceTreeEntryKind::from_walk_kind(walk_entry.file_type);
        if !subpath.is_root() && validated.is_excluded(rel_under_scope, kind) {
            continue;
        }
        let depth = rel_under_scope.split('/').count();
        if kind == WorkspaceTreeEntryKind::Directory && depth == validated.max_depth {
            has_dir_at_max_depth = true;
        }
        entries.push(RawTreeEntry {
            rel_path: rel_under_scope.to_owned(),
            kind,
            byte_size: walk_entry.byte_len,
            modified_unix_ms: walk_entry
                .modified_unix_secs
                .map(|secs| secs.saturating_mul(1_000)),
        });
    }

    let walk_hit_max_depth =
        has_dir_at_max_depth && report.limit_reason == Some(WalkLimitReason::MaxDepth);
    let walk_hit_max_entries = matches!(
        report.limit_reason,
        Some(WalkLimitReason::MaxEntries | WalkLimitReason::MaxScannedEntries)
    );

    RawTreeInput {
        root_label,
        entries,
        walk_hit_max_depth,
        walk_hit_max_entries,
        broker_truncated: false,
        depth_limited_dirs: BTreeSet::new(),
    }
}
