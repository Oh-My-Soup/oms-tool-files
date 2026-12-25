//! The brokered `glob` tool for recursive mtime-recency-ranked file discovery.
//!
//! Operates strictly through [`oms_sdk::HostCapProxy::fs_glob`] and bounded
//! [`oms_sdk::HostCapProxy::fs_stat`] calls for modification-time recency ranking (`CS-19`).

use std::cmp::Ordering;

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ConflictFootprint, ContentBlock, FsConstraints, MountMode,
    RelativeResourcePath, ResourceHandleId, SchedulingClass, SpeculationClass, ToolDescriptor,
    ToolInvocation, ToolOutput,
};
use oms_platform_fs_safe::FsSafeError;
use oms_sdk::{
    EpochSnapshot, HostFsEntryKind, HostFsGlobRequest, HostFsStatRequest, SdkError, Tool,
    ToolExecutionContext, fs_grant::authorize_fs_glob,
};
use serde::{Deserialize, Serialize};

use crate::{
    DEFAULT_ROOT_HANDLE, format_skipped_entries_note,
    glob_filter::{GlobFilterSet, has_hidden_component, strip_scope_prefix},
    resolve_root_handle, workspace_read,
};

/// Default maximum results returned by `glob` when `max_results` is omitted.
pub const DEFAULT_GLOB_MAX_RESULTS: u32 = 200;

/// Hard upper bound on results returned by a single `glob` invocation (`CS-37`).
pub const MAX_GLOB_RESULTS_CAP: u32 = 1000;

/// Maximum brokered `fs_glob` matches fetched before local filtering and mtime ranking (`CS-37`).
///
/// Matches the `oms-security-runtime` broker ceiling (`2,000`) so sorting and `!glob` exclusions
/// operate over the full broker window rather than cutting off prematurely at `max_results * 2`.
const BROKER_GLOB_FETCH_CAP: u32 = 2000;

/// Maximum brokered `fs_stat` calls performed to rank brokered glob matches by recency (`CS-37`).
const MAX_STAT_ENRICH_ENTRIES: usize = BROKER_GLOB_FETCH_CAP as usize;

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
    #[serde(default)]
    include_hidden: Option<bool>,
    #[serde(default)]
    exclude: Option<Vec<String>>,
    #[serde(default)]
    file_type: Option<GlobFileType>,
    #[serde(default)]
    max_results: Option<u32>,
}

/// Strictly brokered recursive mtime-recency-ranked file discovery tool (`glob`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GlobTool;

impl GlobTool {
    /// Create a strictly brokered [`GlobTool`] dispatching through [`oms_sdk::HostCapProxy::fs_glob`].
    pub const fn new() -> Self {
        Self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RankedGlobEntry {
    relative_path: RelativeResourcePath,
    kind: HostFsEntryKind,
    byte_size: u64,
    modified_unix_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlobTruncationReason {
    /// The broker scan reached its match/traversal ceiling before all files were inspected.
    BrokerTruncated,
    /// All matching files were retrieved from the broker and cut locally to `max_results`.
    MaxResults,
}

impl GlobTruncationReason {
    const fn as_str(self) -> &'static str {
        match self {
            Self::BrokerTruncated => "broker_truncated",
            Self::MaxResults => "max_results",
        }
    }
}

struct GlobSearchOutcome {
    entries: Vec<RankedGlobEntry>,
    truncation: Option<GlobTruncationReason>,
    ranked_by_mtime: bool,
    skipped_entries: u64,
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
            description: "Recursively discover files and directories beneath an authorized root handle via `HostCapProxy::fs_glob`, ranked by modification-time recency, supporting `!glob` exclusions, hidden-file toggle, and file-type filters. Respects `.gitignore` rules enforced by the broker."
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
        let file_type = input.file_type.unwrap_or_default();

        // Fail closed (`CS-34`): require an explicit matching glob grant; empty grants never bypass.
        if !authorize_fs_glob(
            &invocation.granted_capabilities,
            &root_handle,
            &relative_path,
            true,
        ) {
            return Err(SdkError::CapabilityDenied(format!(
                "glob under `{}` on root `{root_handle}` denied by granted capabilities",
                relative_path.as_str()
            )));
        }

        let epochs = EpochSnapshot::from_invocation(&invocation);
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

        let broker_pattern = filter_set.broker_glob_pattern();
        let resp = ctx
            .host_caps
            .fs_glob(HostFsGlobRequest {
                root_handle: root_handle.clone(),
                relative_path: relative_path.clone(),
                pattern: broker_pattern,
                max_results: BROKER_GLOB_FETCH_CAP,
                include_hidden,
                lease_epoch: epochs.lease_epoch,
                policy_epoch: epochs.policy_epoch,
                capability_epoch: epochs.capability_epoch,
            })
            .await?;

        let mut outcome = run_broker_glob_postprocess(
            resp,
            &ctx,
            &root_handle,
            &relative_path,
            &filter_set,
            include_hidden,
            file_type,
            epochs,
        )
        .await?;

        // Rank by mtime descending (newest first, `None` last), tie-breaking lexicographically.
        outcome.entries.sort_by(compare_ranked_entry);

        let post_filter_matched = outcome.entries.len();
        let cap = max_results as usize;
        if outcome.entries.len() > cap {
            outcome.entries.truncate(cap);
            // Never overwrite `BrokerTruncated` with `MaxResults`: if the broker truncated first,
            // `post_filter_matched` is only a lower bound and newer files may have been omitted.
            if outcome.truncation.is_none() {
                outcome.truncation = Some(GlobTruncationReason::MaxResults);
            }
        }

        let returned_count = outcome.entries.len();
        let truncated = outcome.truncation.is_some();
        ctx.progress
            .emit(
                format!("found {returned_count} match(es) under `{scope_display}`"),
                Some(returned_count as u64),
                None,
            )
            .await?;

        let text = format_glob_text(
            &outcome.entries,
            post_filter_matched,
            outcome.truncation,
            filter_set.has_exclusions(),
            outcome.skipped_entries,
        );

        let entries_json: Vec<serde_json::Value> = outcome
            .entries
            .iter()
            .map(|entry| {
                let mut obj = serde_json::json!({
                    "path": entry.relative_path.as_str(),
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
            "entry_count": returned_count,
            "total_matched": post_filter_matched,
            "truncated": truncated,
            "skipped_entries": outcome.skipped_entries,
            "ranked_by_mtime": outcome.ranked_by_mtime,
            "entries": entries_json,
        });
        if let (Some(reason), Some(map)) = (outcome.truncation, details_json.as_object_mut()) {
            map.insert(
                "limit_reason".to_owned(),
                serde_json::Value::String(reason.as_str().to_owned()),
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

fn format_glob_text(
    entries: &[RankedGlobEntry],
    post_filter_matched: usize,
    truncation: Option<GlobTruncationReason>,
    has_exclusions: bool,
    skipped_entries: u64,
) -> String {
    let returned_count = entries.len();
    let skipped_note = (skipped_entries > 0).then(|| format_skipped_entries_note(skipped_entries));

    if entries.is_empty() {
        let base = match truncation {
            Some(GlobTruncationReason::BrokerTruncated) if has_exclusions => {
                "No files matched after exclusions within the truncated broker scan; matching files may exist beyond the scan limit. Narrow `path` or `pattern`."
            }
            Some(GlobTruncationReason::BrokerTruncated) => {
                "No files found matching pattern (partial scan truncated by broker limit; narrow `path` or `pattern`)."
            }
            Some(GlobTruncationReason::MaxResults) | None => "No files found matching pattern",
        };
        return match skipped_note {
            Some(note) => format!("{base}\n{note}"),
            None => base.to_owned(),
        };
    }

    let mut lines: Vec<String> = entries
        .iter()
        .map(|entry| {
            if entry.kind == HostFsEntryKind::Directory {
                format!("{}/", entry.relative_path.as_str())
            } else {
                entry.relative_path.as_str().to_owned()
            }
        })
        .collect();

    match truncation {
        Some(GlobTruncationReason::BrokerTruncated) => {
            lines.push(format!(
                "[Partial results: showing {returned_count} entries from a truncated broker scan (truncated: broker_truncated); newer files or matches after exclusions may be omitted — narrow `path` or `pattern`]"
            ));
        }
        Some(GlobTruncationReason::MaxResults) => {
            lines.push(format!(
                "[Showing {returned_count} of {post_filter_matched} matched entries (truncated: max_results); narrow `path` or `pattern` to see more]"
            ));
        }
        None => {}
    }

    if let Some(note) = skipped_note {
        lines.push(note);
    }

    lines.join("\n")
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
    epochs: EpochSnapshot,
) -> Result<GlobSearchOutcome, SdkError> {
    let skipped_entries = resp.skipped_entries;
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
        if !filter_set.matches_entry(rel_under_scope, entry.kind == HostFsEntryKind::Directory) {
            continue;
        }
        matched.push(RankedGlobEntry {
            relative_path: entry.relative_path,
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
        match ctx
            .host_caps
            .fs_stat(HostFsStatRequest {
                root_handle: root_handle.clone(),
                relative_path: entry.relative_path.clone(),
                lease_epoch: epochs.lease_epoch,
                policy_epoch: epochs.policy_epoch,
                capability_epoch: epochs.capability_epoch,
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
        truncation: resp
            .truncated
            .then_some(GlobTruncationReason::BrokerTruncated),
        ranked_by_mtime,
        skipped_entries,
    })
}

fn compare_ranked_entry(left: &RankedGlobEntry, right: &RankedGlobEntry) -> Ordering {
    match (left.modified_unix_ms, right.modified_unix_ms) {
        (Some(left_ts), Some(right_ts)) => right_ts.cmp(&left_ts).then_with(|| {
            left.relative_path
                .as_str()
                .cmp(right.relative_path.as_str())
        }),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => left
            .relative_path
            .as_str()
            .cmp(right.relative_path.as_str()),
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

pub(crate) fn is_fs_stat_unsupported(error: &SdkError) -> bool {
    matches!(error, SdkError::CapabilityDenied(msg) if msg.contains("fs_stat is not supported"))
}
