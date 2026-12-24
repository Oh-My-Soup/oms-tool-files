//! The brokered `glob` tool for recursive mtime-recency-ranked file discovery.
//!
//! Operates through [`oms_sdk::HostCapProxy::fs_glob`] (plus bounded [`oms_sdk::HostCapProxy::fs_stat`]
//! calls for modification-time recency ranking), with optional confined local workspace execution
//! strictly via [`oms_platform_fs_safe::walk_confined`] when configured with a [`SafeDir`].

use std::{cmp::Ordering, collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilityEpoch, CapabilitySpec, ConflictFootprint, ContentBlock,
    FsConstraints, LeaseEpoch, MountMode, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
    SchedulingClass, SpeculationClass, ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_platform_fs_safe::{
    DEFAULT_WALK_MAX_DEPTH, EntryKind, FsSafeError, SafeDir, WalkConfig, WalkLimitReason,
    walk_confined,
};
use oms_sdk::{
    HostFsEntryKind, HostFsGlobRequest, HostFsListRequest, HostFsStatRequest, SdkError, Tool,
    ToolExecutionContext, fs_grant::authorize_fs_glob,
};
use serde::{Deserialize, Serialize};

use crate::{
    DEFAULT_ROOT_HANDLE, extract_fencing_epochs,
    glob_filter::{
        GlobFilterSet, has_hidden_component, strip_scope_prefix, top_level_sibling_exclusions,
    },
    resolve_root_handle, workspace_read,
};

/// Default maximum results returned by `glob` when `max_results` is omitted.
pub const DEFAULT_GLOB_MAX_RESULTS: u32 = 200;

/// Hard upper bound on results returned by a single `glob` invocation (`CS-37`).
pub const MAX_GLOB_RESULTS_CAP: u32 = 1000;

/// Maximum brokered `fs_glob` matches fetched before local filtering & mtime ranking (`CS-37`).
const BROKER_GLOB_FETCH_CAP: u32 = 2000;

/// Maximum brokered `fs_stat` calls performed to rank brokered glob matches by recency (`CS-37`).
const MAX_STAT_ENRICH_ENTRIES: usize = 500;

/// Maximum entries collected during a confined local walk (`CS-37`).
const LOCAL_WALK_MAX_ENTRIES: usize = 10_000;

/// File-type filter for [`GlobTool`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlobFileType {
    /// Regular files only.
    File,
    /// Directories only.
    Dir,
    /// Both files and directories.
    #[default]
    Any,
}

impl GlobFileType {
    const fn matches_host_kind(self, kind: HostFsEntryKind) -> bool {
        match self {
            Self::File => matches!(kind, HostFsEntryKind::File),
            Self::Dir => matches!(kind, HostFsEntryKind::Directory),
            Self::Any => matches!(kind, HostFsEntryKind::File | HostFsEntryKind::Directory),
        }
    }

    const fn matches_walk_kind(self, kind: EntryKind) -> bool {
        match self {
            Self::File => matches!(kind, EntryKind::File),
            Self::Dir => matches!(kind, EntryKind::Directory),
            Self::Any => matches!(kind, EntryKind::File | EntryKind::Directory),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Dir => "dir",
            Self::Any => "any",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GlobInput {
    #[serde(default)]
    root_handle: Option<String>,
    #[serde(default)]
    pattern: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default, alias = "hidden")]
    include_hidden: Option<bool>,
    #[serde(default, alias = "gitignore")]
    respect_gitignore: Option<bool>,
    #[serde(default)]
    exclude: Option<Vec<String>>,
    #[serde(default)]
    file_type: Option<GlobFileType>,
    #[serde(default, alias = "limit")]
    max_results: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfinedRootMode {
    /// Prefer `HostCapProxy::fs_glob`; fall back to the registered `SafeDir` strictly when the
    /// proxy reports `fs_glob` unsupported.
    FallbackWhenUnsupported,
    /// Execute directly against the registered confined `SafeDir` via `walk_confined`.
    Direct,
}

#[derive(Clone)]
struct RegisteredConfinedRoot {
    dir: Arc<SafeDir>,
    mode: ConfinedRootMode,
}

/// Brokered recursive mtime-recency-ranked file discovery tool (`glob`).
#[derive(Clone, Default)]
pub struct GlobTool {
    confined_roots: BTreeMap<ResourceHandleId, RegisteredConfinedRoot>,
}

impl std::fmt::Debug for GlobTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let handles: Vec<&str> = self
            .confined_roots
            .keys()
            .map(ResourceHandleId::as_str)
            .collect();
        formatter
            .debug_struct("GlobTool")
            .field("confined_roots", &handles)
            .finish()
    }
}

impl GlobTool {
    /// Create a strictly brokered [`GlobTool`] dispatching through [`oms_sdk::HostCapProxy::fs_glob`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a confined [`SafeDir`] for `root_handle` used as a fallback strictly when the
    /// active `HostCapProxy` does not implement `fs_glob`.
    pub fn with_confined_root(mut self, root_handle: ResourceHandleId, dir: Arc<SafeDir>) -> Self {
        self.confined_roots.insert(
            root_handle,
            RegisteredConfinedRoot {
                dir,
                mode: ConfinedRootMode::FallbackWhenUnsupported,
            },
        );
        self
    }

    /// Register a confined [`SafeDir`] for `root_handle` to run `walk_confined` directly for
    /// in-process hosts without a separate `fs_glob` broker implementation.
    ///
    /// Execution still revalidates fencing epochs, `root_handle`, and directory-listing authority
    /// via [`oms_sdk::HostCapProxy::fs_list`] before touching `dir`.
    pub fn with_direct_confined_root(
        mut self,
        root_handle: ResourceHandleId,
        dir: Arc<SafeDir>,
    ) -> Self {
        self.confined_roots.insert(
            root_handle,
            RegisteredConfinedRoot {
                dir,
                mode: ConfinedRootMode::Direct,
            },
        );
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RankedGlobEntry {
    relative_path: String,
    kind: HostFsEntryKind,
    byte_size: u64,
    modified_unix_ms: Option<u64>,
}

struct GlobSearchOutcome {
    entries: Vec<RankedGlobEntry>,
    truncated: bool,
    limit_reason: Option<&'static str>,
    ranked_by_mtime: bool,
}

#[async_trait]
impl Tool for GlobTool {
    #[expect(
        clippy::expect_used,
        reason = "DEFAULT_ROOT_HANDLE is a constant valid handle id"
    )]
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: "glob".to_owned(),
            description: "Recursively discover files and directories beneath an authorized root handle, ranked by modification-time recency, supporting `!glob` exclusions, `.gitignore`, hidden filtering, and file-type filters."
                .to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "root_handle": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Opaque host-authorized root directory handle (defaults to \"workspace\" when omitted)."
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern(s) to match (defaults to \"**/*\"). Supports `;`-separated patterns and `!glob` exclusions."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional relative subdirectory beneath root_handle scoping the search."
                    },
                    "include_hidden": {
                        "type": "boolean",
                        "description": "Include dotfiles and hidden directories (defaults to false)."
                    },
                    "respect_gitignore": {
                        "type": "boolean",
                        "description": "Respect `.gitignore` files and skip `.git` directories (defaults to true)."
                    },
                    "exclude": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional list of exclusion glob patterns (with or without leading `!`)."
                    },
                    "file_type": {
                        "type": "string",
                        "enum": ["file", "dir", "any"],
                        "description": "Restrict matches to regular files, directories, or both (defaults to \"any\")."
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_GLOB_RESULTS_CAP,
                        "description": "Maximum number of matched entries to return (defaults to 200, capped at 1000)."
                    }
                }
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: Some(workspace_read()),
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![CapabilitySpec::FsRead {
                root_handle: ResourceHandleId::new(DEFAULT_ROOT_HANDLE)
                    .expect("static root handle must be valid"),
                subpath: None,
                constraints: FsConstraints {
                    max_read_bytes: None,
                    allow_list_dir: true,
                    allow_subdirectories: true,
                    allowed_extensions: Vec::new(),
                },
            }],
        }
    }

    fn invocation_capabilities(
        &self,
        arguments: &serde_json::Value,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        let input: GlobInput = serde_json::from_value(arguments.clone()).map_err(|error| {
            SdkError::InvalidArgument(format!("invalid glob arguments: {error}"))
        })?;
        let root_handle = resolve_root_handle(input.root_handle)?;
        let subpath = match input.path {
            None => None,
            Some(raw) => {
                let parsed = RelativeResourcePath::parse(&raw)?;
                (!parsed.is_root()).then_some(parsed)
            }
        };
        Ok(vec![CapabilitySpec::FsRead {
            root_handle,
            subpath,
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        }])
    }

    fn invocation_footprint(&self, arguments: &serde_json::Value) -> Option<ConflictFootprint> {
        let root_handle = arguments
            .get("root_handle")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let resolved = resolve_root_handle(root_handle).ok()?;
        Some(ConflictFootprint {
            read_resources: vec![resolved],
            ..ConflictFootprint::default()
        })
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "glob cancelled before execution".into(),
            ));
        }

        let input: GlobInput =
            serde_json::from_value(invocation.arguments_json.clone()).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid glob arguments: {error}"))
            })?;

        let root_handle = resolve_root_handle(input.root_handle)?;
        let relative_path = match input.path {
            None => RelativeResourcePath::root(),
            Some(raw) => RelativeResourcePath::parse(&raw)?,
        };

        let max_results = match input.max_results {
            None => DEFAULT_GLOB_MAX_RESULTS,
            Some(0) => {
                return Err(SdkError::InvalidArgument(
                    "glob max_results must be >= 1".into(),
                ));
            }
            Some(limit) => limit.min(MAX_GLOB_RESULTS_CAP),
        };

        let pattern_display = input.pattern.clone().unwrap_or_else(|| "**/*".to_owned());
        let filter_set =
            GlobFilterSet::parse(input.pattern.as_deref(), None, input.exclude.as_deref())?;
        let include_hidden = input.include_hidden.unwrap_or(false);
        let respect_gitignore = input.respect_gitignore.unwrap_or(true);
        let file_type = input.file_type.unwrap_or_default();

        let (lease_epoch, policy_epoch, capability_epoch) = extract_fencing_epochs(&invocation);
        let scope_display = if relative_path.is_root() {
            "."
        } else {
            relative_path.as_str()
        };

        ctx.progress
            .emit(
                format!("searching `{pattern_display}` under `{scope_display}`"),
                None,
                None,
            )
            .await?;

        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled("glob cancelled before search".into()));
        }

        let registered_local = self.confined_roots.get(&root_handle);
        let epochs = (lease_epoch, policy_epoch, capability_epoch);
        let mut outcome = match registered_local {
            Some(local) if local.mode == ConfinedRootMode::Direct || !respect_gitignore => {
                authorize_local_glob(&invocation, &ctx, &root_handle, &relative_path, epochs)
                    .await?;
                let local_outcome = run_local_confined_glob(
                    &local.dir,
                    &relative_path,
                    &filter_set,
                    include_hidden,
                    respect_gitignore,
                    file_type,
                )?;
                verify_nested_list_authority(
                    &ctx,
                    &root_handle,
                    &relative_path,
                    &local_outcome.entries,
                    epochs,
                )
                .await?;
                local_outcome
            }
            maybe_local => {
                if !respect_gitignore {
                    return Err(SdkError::InvalidArgument(
                        "glob `respect_gitignore: false` is not supported in brokered-only mode because HostFsGlobRequest enforces `.gitignore` rules; register a confined root or omit `respect_gitignore`"
                            .into(),
                    ));
                }
                let broker_pattern = filter_set.broker_glob_pattern();
                let fetch_limit = max_results
                    .saturating_mul(2)
                    .clamp(200, BROKER_GLOB_FETCH_CAP);
                let broker_result = ctx
                    .host_caps
                    .fs_glob(HostFsGlobRequest {
                        root_handle: root_handle.clone(),
                        relative_path: relative_path.clone(),
                        pattern: broker_pattern,
                        max_results: fetch_limit,
                        include_hidden,
                        lease_epoch,
                        policy_epoch,
                        capability_epoch,
                    })
                    .await;

                match broker_result {
                    Ok(resp) => {
                        run_broker_glob_postprocess(
                            resp,
                            &ctx,
                            &root_handle,
                            &relative_path,
                            &filter_set,
                            include_hidden,
                            file_type,
                            epochs,
                        )
                        .await?
                    }
                    Err(err) if is_fs_glob_unsupported(&err) => {
                        if let Some(local) = maybe_local {
                            authorize_local_glob(
                                &invocation,
                                &ctx,
                                &root_handle,
                                &relative_path,
                                epochs,
                            )
                            .await?;
                            let local_outcome = run_local_confined_glob(
                                &local.dir,
                                &relative_path,
                                &filter_set,
                                include_hidden,
                                respect_gitignore,
                                file_type,
                            )?;
                            verify_nested_list_authority(
                                &ctx,
                                &root_handle,
                                &relative_path,
                                &local_outcome.entries,
                                epochs,
                            )
                            .await?;
                            local_outcome
                        } else {
                            return Err(err);
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
        };

        // Rank by mtime descending (newest first, `None` last), tie-breaking lexicographically.
        outcome.entries.sort_by(compare_ranked_entry);

        let total_matched = outcome.entries.len();
        let cap = max_results as usize;
        if outcome.entries.len() > cap {
            outcome.entries.truncate(cap);
            outcome.truncated = true;
            outcome.limit_reason = Some("max_results");
        }

        let returned_count = outcome.entries.len();
        ctx.progress
            .emit(
                format!("found {returned_count} match(es) under `{scope_display}`"),
                Some(returned_count as u64),
                None,
            )
            .await?;

        let text = if outcome.entries.is_empty() {
            if outcome.truncated {
                "No files found matching pattern (partial scan truncated by traversal limit)."
                    .to_owned()
            } else {
                "No files found matching pattern".to_owned()
            }
        } else {
            let mut lines: Vec<String> = outcome
                .entries
                .iter()
                .map(|entry| {
                    if entry.kind == HostFsEntryKind::Directory {
                        format!("{}/", entry.relative_path)
                    } else {
                        entry.relative_path.clone()
                    }
                })
                .collect();
            if outcome.truncated {
                let reason = outcome.limit_reason.unwrap_or("limit");
                if total_matched > returned_count {
                    lines.push(format!(
                        "[Showing {returned_count} of {total_matched} matched entries (truncated: {reason}); narrow `path` or `pattern` to see more]"
                    ));
                } else {
                    lines.push(format!(
                        "[Partial results: {returned_count} entries shown (truncated: {reason}); narrow `path` or `pattern` for complete results]"
                    ));
                }
            }
            lines.join("\n")
        };

        let entries_json: Vec<serde_json::Value> = outcome
            .entries
            .iter()
            .map(|entry| {
                let mut obj = serde_json::json!({
                    "path": entry.relative_path,
                    "kind": entry.kind,
                    "byte_size": entry.byte_size,
                });
                if let (Some(mtime), Some(map)) = (entry.modified_unix_ms, obj.as_object_mut()) {
                    map.insert(
                        "modified_unix_ms".to_owned(),
                        serde_json::Value::Number(mtime.into()),
                    );
                }
                obj
            })
            .collect();

        let mut details_json = serde_json::json!({
            "path": relative_path.as_str(),
            "pattern": pattern_display,
            "file_type": file_type.as_str(),
            "include_hidden": include_hidden,
            "respect_gitignore": respect_gitignore,
            "entry_count": returned_count,
            "total_matched": total_matched,
            "truncated": outcome.truncated,
            "ranked_by_mtime": outcome.ranked_by_mtime,
            "entries": entries_json,
        });
        if let (Some(reason), Some(map)) = (outcome.limit_reason, details_json.as_object_mut()) {
            map.insert(
                "limit_reason".to_owned(),
                serde_json::Value::String(reason.to_owned()),
            );
        }

        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal broker post-processing helper passing invocation parameters directly"
)]
async fn run_broker_glob_postprocess(
    resp: oms_sdk::HostFsGlobResponse,
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    scope_dir: &RelativeResourcePath,
    filter_set: &GlobFilterSet,
    include_hidden: bool,
    file_type: GlobFileType,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<GlobSearchOutcome, SdkError> {
    let mut matched = Vec::new();
    for entry in resp.entries {
        if !file_type.matches_host_kind(entry.kind) {
            continue;
        }
        let rel_str = entry.relative_path.as_str();
        let Some(rel_under_scope) = strip_scope_prefix(scope_dir, rel_str) else {
            continue;
        };
        if !include_hidden && has_hidden_component(rel_under_scope) {
            continue;
        }
        if !filter_set.matches(rel_under_scope) {
            continue;
        }
        matched.push(RankedGlobEntry {
            relative_path: rel_str.to_owned(),
            kind: entry.kind,
            byte_size: entry.byte_size,
            modified_unix_ms: None,
        });
    }

    // Best-effort mtime enrichment via `HostCapProxy::fs_stat` (bounded, stops on unsupported,
    // propagates `StaleEpoch` fail-closed).
    let mut ranked_by_mtime = false;
    let stat_limit = matched.len().min(MAX_STAT_ENRICH_ENTRIES);
    for entry in matched.iter_mut().take(stat_limit) {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "glob cancelled during mtime stat enrichment".into(),
            ));
        }
        let Ok(rel_path) = RelativeResourcePath::parse(&entry.relative_path) else {
            continue;
        };
        match ctx
            .host_caps
            .fs_stat(HostFsStatRequest {
                root_handle: root_handle.clone(),
                relative_path: rel_path,
                lease_epoch: epochs.0,
                policy_epoch: epochs.1,
                capability_epoch: epochs.2,
            })
            .await
        {
            Ok(stat) => {
                if let Some(mtime) = stat.modified_unix_ms {
                    entry.modified_unix_ms = Some(mtime);
                    ranked_by_mtime = true;
                }
            }
            Err(SdkError::StaleEpoch(msg)) => return Err(SdkError::StaleEpoch(msg)),
            Err(err) if is_fs_stat_unsupported(&err) => break,
            Err(_) => {}
        }
    }

    Ok(GlobSearchOutcome {
        entries: matched,
        truncated: resp.truncated,
        limit_reason: resp.truncated.then_some("broker_truncated"),
        ranked_by_mtime,
    })
}

async fn authorize_local_glob(
    invocation: &ToolInvocation,
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    scope_dir: &RelativeResourcePath,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<(), SdkError> {
    if !invocation.granted_capabilities.is_empty()
        && !authorize_fs_glob(
            &invocation.granted_capabilities,
            root_handle,
            scope_dir,
            true,
        )
    {
        return Err(SdkError::CapabilityDenied(format!(
            "glob under `{}` on root `{root_handle}` denied by granted capabilities",
            scope_dir.as_str()
        )));
    }
    ctx.host_caps
        .fs_list(HostFsListRequest {
            root_handle: root_handle.clone(),
            relative_path: scope_dir.clone(),
            max_entries: 1,
            lease_epoch: epochs.0,
            policy_epoch: epochs.1,
            capability_epoch: epochs.2,
        })
        .await
        .map(|_| ())
}

async fn verify_nested_list_authority(
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    scope_dir: &RelativeResourcePath,
    entries: &[RankedGlobEntry],
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<(), SdkError> {
    let nested_dir = entries.iter().find_map(|entry| {
        let rel_under_scope = strip_scope_prefix(scope_dir, &entry.relative_path)?;
        let (first_child, _) = rel_under_scope.split_once('/')?;
        let full_dir = if scope_dir.is_root() {
            first_child.to_owned()
        } else {
            format!("{}/{first_child}", scope_dir.as_str())
        };
        RelativeResourcePath::parse(&full_dir).ok()
    });
    let Some(subdir) = nested_dir else {
        return Ok(());
    };
    match ctx
        .host_caps
        .fs_list(HostFsListRequest {
            root_handle: root_handle.clone(),
            relative_path: subdir,
            max_entries: 1,
            lease_epoch: epochs.0,
            policy_epoch: epochs.1,
            capability_epoch: epochs.2,
        })
        .await
    {
        Ok(_) | Err(SdkError::NotFound(_)) => Ok(()),
        Err(err) => Err(err),
    }
}

fn run_local_confined_glob(
    safe_dir: &SafeDir,
    scope_dir: &RelativeResourcePath,
    filter_set: &GlobFilterSet,
    include_hidden: bool,
    respect_gitignore: bool,
    file_type: GlobFileType,
) -> Result<GlobSearchOutcome, SdkError> {
    if !scope_dir.is_root() {
        let info = safe_dir
            .stat_entry(scope_dir.as_str())
            .map_err(map_fs_safe_error)?;
        if info.kind != EntryKind::Directory {
            return Err(SdkError::InvalidArgument(format!(
                "glob path `{}` is not a directory",
                scope_dir.as_str()
            )));
        }
    }

    let mut exclude_patterns = top_level_sibling_exclusions(safe_dir, scope_dir);
    if scope_dir.is_root() {
        exclude_patterns.extend(filter_set.walk_exclude_patterns());
    }

    let config = WalkConfig {
        max_depth: DEFAULT_WALK_MAX_DEPTH,
        max_entries: LOCAL_WALK_MAX_ENTRIES,
        follow_symlinks: false,
        include_hidden,
        exclude_patterns,
        respect_gitignore_names: respect_gitignore,
    };

    let report = walk_confined(safe_dir, &config).map_err(map_fs_safe_error)?;
    let mut entries = Vec::new();
    let mut ranked_by_mtime = false;

    for walk_entry in report.entries {
        if !file_type.matches_walk_kind(walk_entry.file_type) {
            continue;
        }
        let Some(rel_under_scope) = strip_scope_prefix(scope_dir, &walk_entry.rel_path) else {
            continue;
        };
        if !filter_set.matches(rel_under_scope) {
            continue;
        }
        let modified_unix_ms = walk_entry
            .modified_unix_secs
            .map(|secs| secs.saturating_mul(1000));
        if modified_unix_ms.is_some() {
            ranked_by_mtime = true;
        }
        entries.push(RankedGlobEntry {
            relative_path: walk_entry.rel_path,
            kind: map_walk_kind(walk_entry.file_type),
            byte_size: walk_entry.byte_len,
            modified_unix_ms,
        });
    }

    let limit_reason = report.limit_reason.map(|reason| match reason {
        WalkLimitReason::MaxEntries => "max_entries",
        WalkLimitReason::MaxDepth => "max_depth",
        WalkLimitReason::MaxScannedEntries => "max_scanned_entries",
    });

    Ok(GlobSearchOutcome {
        entries,
        truncated: report.truncated,
        limit_reason,
        ranked_by_mtime,
    })
}

fn compare_ranked_entry(left: &RankedGlobEntry, right: &RankedGlobEntry) -> Ordering {
    match (left.modified_unix_ms, right.modified_unix_ms) {
        (Some(left_ts), Some(right_ts)) => right_ts
            .cmp(&left_ts)
            .then_with(|| left.relative_path.cmp(&right.relative_path)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => left.relative_path.cmp(&right.relative_path),
    }
}

const fn map_walk_kind(kind: EntryKind) -> HostFsEntryKind {
    match kind {
        EntryKind::File => HostFsEntryKind::File,
        EntryKind::Directory => HostFsEntryKind::Directory,
        EntryKind::Symlink => HostFsEntryKind::Symlink,
        EntryKind::Other => HostFsEntryKind::Other,
    }
}

pub(crate) fn map_fs_safe_error(error: FsSafeError) -> SdkError {
    match error {
        FsSafeError::PathTraversal { .. }
        | FsSafeError::AbsolutePathNotAllowed { .. }
        | FsSafeError::SymlinkBlocked { .. }
        | FsSafeError::PathEscape { .. }
        | FsSafeError::PermissionDenied { .. }
        | FsSafeError::ReservedMetadataPath { .. } => SdkError::CapabilityDenied(error.to_string()),
        FsSafeError::NotFound { .. } => SdkError::NotFound(error.to_string()),
        FsSafeError::InvalidPath { .. }
        | FsSafeError::NotARegularFile { .. }
        | FsSafeError::NotADirectory { .. } => SdkError::InvalidArgument(error.to_string()),
        other => SdkError::Internal(other.to_string()),
    }
}

pub(crate) fn is_fs_glob_unsupported(error: &SdkError) -> bool {
    matches!(error, SdkError::CapabilityDenied(msg) if msg.contains("fs_glob is not supported"))
}

fn is_fs_stat_unsupported(error: &SdkError) -> bool {
    matches!(error, SdkError::CapabilityDenied(msg) if msg.contains("fs_stat is not supported"))
}
