//! Brokered `tree` tool ([`WorkspaceTreeTool`]) exposing confined, mtime-prioritized workspace
//! trees to models via [`oms_sdk::Tool`].
//!
//! Enforces `R13` capability confinement across every execution path:
//! - Strictly brokered mode dispatches through [`oms_sdk::HostCapProxy`] callbacks
//!   (`fs_glob` + `fs_stat`, or `fs_list` fallback only when `fs_glob` is unsupported).
//! - Direct and fallback confined [`SafeDir`] modes revalidate `granted_capabilities`, fencing
//!   epochs, and every visited directory via iterative-deepening [`oms_sdk::HostCapProxy::fs_list`]
//!   BEFORE opening any directory (`R13`, `B3`, `CS-34`).

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ConflictFootprint, ContentBlock, FsConstraints, MountMode,
    RelativeResourcePath, ResourceHandleId, SchedulingClass, SpeculationClass, ToolDescriptor,
    ToolInvocation, ToolOutput,
};
use oms_platform_fs_safe::{DEFAULT_WALK_MAX_DEPTH, SafeDir, WalkLimitReason};
use oms_sdk::{
    EpochSnapshot, HostFsListRequest, SdkError, Tool, ToolExecutionContext,
    fs_grant::{authorize_fs_glob, authorize_fs_list},
};
use serde::Deserialize;

use crate::{
    DEFAULT_ROOT_HANDLE,
    glob_filter::{
        AuthorizedWalkParams, has_hidden_component, strip_scope_prefix, walk_confined_authorized,
    },
    resolve_root_handle, workspace_read,
    workspace_tree::{
        DEFAULT_WORKSPACE_TREE_MAX_DEPTH, DEFAULT_WORKSPACE_TREE_MAX_ENTRIES,
        DEFAULT_WORKSPACE_TREE_MAX_LINES, DEFAULT_WORKSPACE_TREE_MAX_OUTPUT_BYTES,
        DEFAULT_WORKSPACE_TREE_PER_DIR_LIMIT, MAX_TREE_WALK_SCAN_ENTRIES,
        MAX_WORKSPACE_TREE_DEPTH_CAP, MAX_WORKSPACE_TREE_ENTRIES_CAP, MAX_WORKSPACE_TREE_LINES_CAP,
        MAX_WORKSPACE_TREE_OUTPUT_BYTES_CAP, MAX_WORKSPACE_TREE_PER_DIR_LIMIT_CAP, RawTreeInput,
        TreeMetadataMode, TreeRenderStyle, TreeSortOrder, ValidatedTreeConfig,
        WORKSPACE_TREE_TOOL_ID, WorkspaceTree, WorkspaceTreeConfig, WorkspaceTreeEntryKind,
        WorkspaceTreeNode, raw_input_from_walk_report, validate_safe_dir_scope,
    },
    workspace_tree_assemble::assemble_workspace_tree,
    workspace_tree_broker::{BrokeredWorkspaceTreeRequest, run_broker_tree, try_broker_glob_tree},
};

/// Hard cap on entries serialized into `ToolOutput::details_json["entries"]` so large trees stay
/// cleanly beneath RPC wire frame limits (`CS-37`).
const MAX_DETAILS_JSON_ENTRIES: usize = 1_024;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkspaceTreeInput {
    #[serde(default)]
    root_handle: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default, alias = "depth")]
    max_depth: Option<usize>,
    #[serde(default, alias = "limit")]
    max_entries: Option<usize>,
    #[serde(default)]
    per_dir_limit: Option<usize>,
    #[serde(default)]
    max_lines: Option<usize>,
    #[serde(default)]
    max_output_bytes: Option<usize>,
    #[serde(default, alias = "hidden")]
    include_hidden: Option<bool>,
    #[serde(default, alias = "gitignore")]
    respect_gitignore: Option<bool>,
    #[serde(default)]
    use_default_ignores: Option<bool>,
    #[serde(default)]
    exclude: Option<Vec<String>>,
    #[serde(default)]
    style: Option<TreeRenderStyle>,
    #[serde(default)]
    metadata: Option<TreeMetadataMode>,
    #[serde(default)]
    sort_order: Option<TreeSortOrder>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfinedRootMode {
    /// Prefer `HostCapProxy::fs_glob`; fall back to the registered `SafeDir` strictly when the
    /// proxy reports `fs_glob` unsupported.
    FallbackWhenUnsupported,
    /// Execute directly against the registered confined `SafeDir` via `walk_confined_authorized`.
    Direct,
}

#[derive(Clone)]
struct RegisteredConfinedRoot {
    dir: Arc<SafeDir>,
    mode: ConfinedRootMode,
}

/// Brokered recursive mtime-prioritized workspace tree tool (`tree`).
#[derive(Clone, Default)]
pub struct WorkspaceTreeTool {
    confined_roots: BTreeMap<ResourceHandleId, RegisteredConfinedRoot>,
    default_config: WorkspaceTreeConfig,
}

impl std::fmt::Debug for WorkspaceTreeTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let handles: Vec<&str> = self
            .confined_roots
            .keys()
            .map(ResourceHandleId::as_str)
            .collect();
        formatter
            .debug_struct("WorkspaceTreeTool")
            .field("confined_roots", &handles)
            .field("default_config", &self.default_config)
            .finish()
    }
}

impl WorkspaceTreeTool {
    /// Create a strictly brokered [`WorkspaceTreeTool`] dispatching through
    /// [`oms_sdk::HostCapProxy`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Override default [`WorkspaceTreeConfig`] settings used when callers omit optional inputs.
    pub fn with_default_config(mut self, config: WorkspaceTreeConfig) -> Self {
        self.default_config = config;
        self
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

    /// Register a confined [`SafeDir`] for `root_handle` to run `walk_confined_authorized`
    /// directly while revalidating `granted_capabilities`, fencing epochs, and every visited
    /// directory via [`oms_sdk::HostCapProxy::fs_list`].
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

    fn resolve_config(&self, input: &WorkspaceTreeInput) -> WorkspaceTreeConfig {
        let mut config = self.default_config.clone();
        if let Some(max_depth) = input.max_depth {
            config.max_depth = max_depth;
        }
        if let Some(max_entries) = input.max_entries {
            config.max_entries = max_entries;
        }
        if let Some(per_dir_limit) = input.per_dir_limit {
            config.per_dir_limit = Some(per_dir_limit);
        }
        if let Some(max_lines) = input.max_lines {
            config.max_lines = Some(max_lines);
        }
        if let Some(max_output_bytes) = input.max_output_bytes {
            config.max_output_bytes = max_output_bytes;
        }
        if let Some(include_hidden) = input.include_hidden {
            config.include_hidden = include_hidden;
        }
        if let Some(respect_gitignore) = input.respect_gitignore {
            config.respect_gitignore = respect_gitignore;
        }
        if let Some(use_default_ignores) = input.use_default_ignores {
            config.use_default_ignores = use_default_ignores;
        }
        if let Some(ref exclude) = input.exclude {
            config.exclude_patterns.clone_from(exclude);
        }
        if let Some(style) = input.style {
            config.render_style = style;
        }
        if let Some(metadata) = input.metadata {
            config.metadata_mode = metadata;
        }
        if let Some(sort_order) = input.sort_order {
            config.sort_order = sort_order;
        }
        config
    }
}

#[async_trait]
impl Tool for WorkspaceTreeTool {
    #[expect(
        clippy::expect_used,
        reason = "DEFAULT_ROOT_HANDLE is a constant valid handle id"
    )]
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: WORKSPACE_TREE_TOOL_ID.to_owned(),
            description: "Render a confined, modification-time-prioritized recursive directory tree beneath an authorized root handle (surfacing recently edited files first, honoring `.gitignore` and default non-source exclusions, with bounded depth, entries, and output size)."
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
                    "path": {
                        "type": "string",
                        "description": "Optional relative subdirectory beneath root_handle anchoring the tree."
                    },
                    "max_depth": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_WORKSPACE_TREE_DEPTH_CAP,
                        "description": format!("Maximum directory depth beneath path (defaults to {DEFAULT_WORKSPACE_TREE_MAX_DEPTH}, capped at {MAX_WORKSPACE_TREE_DEPTH_CAP}).")
                    },
                    "max_entries": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_WORKSPACE_TREE_ENTRIES_CAP,
                        "description": format!("Maximum total entries retained in the tree (defaults to {DEFAULT_WORKSPACE_TREE_MAX_ENTRIES}, capped at {MAX_WORKSPACE_TREE_ENTRIES_CAP}).")
                    },
                    "per_dir_limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_WORKSPACE_TREE_PER_DIR_LIMIT_CAP,
                        "description": format!("Maximum children shown per directory before eliding middle entries (defaults to {DEFAULT_WORKSPACE_TREE_PER_DIR_LIMIT}, capped at {MAX_WORKSPACE_TREE_PER_DIR_LIMIT_CAP}).")
                    },
                    "max_lines": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_WORKSPACE_TREE_LINES_CAP,
                        "description": format!("Maximum rendered output lines (defaults to {DEFAULT_WORKSPACE_TREE_MAX_LINES}, capped at {MAX_WORKSPACE_TREE_LINES_CAP}).")
                    },
                    "max_output_bytes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_WORKSPACE_TREE_OUTPUT_BYTES_CAP,
                        "description": format!("Maximum rendered UTF-8 byte length (defaults to {DEFAULT_WORKSPACE_TREE_MAX_OUTPUT_BYTES}, capped at {MAX_WORKSPACE_TREE_OUTPUT_BYTES_CAP}).")
                    },
                    "include_hidden": {
                        "type": "boolean",
                        "description": "Include dot-prefixed hidden files and directories (defaults to false)."
                    },
                    "respect_gitignore": {
                        "type": "boolean",
                        "description": "Respect `.gitignore` files and skip `.git` directories (defaults to true)."
                    },
                    "use_default_ignores": {
                        "type": "boolean",
                        "description": "Prune default non-source directories such as `target`, `node_modules`, `.git`, `dist`, `build`, and `.venv` (defaults to true)."
                    },
                    "exclude": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional list of additional exclusion glob patterns."
                    },
                    "style": {
                        "type": "string",
                        "enum": ["compact", "unicode", "ascii"],
                        "description": "Connector style: compact dash list, Unicode box-drawing, or pure ASCII (defaults to \"compact\")."
                    },
                    "metadata": {
                        "type": "string",
                        "enum": ["aligned", "compact", "none"],
                        "description": "File size and UTC mtime column style (defaults to \"aligned\")."
                    },
                    "sort_order": {
                        "type": "string",
                        "enum": ["mtime_desc_propagated", "mtime_desc_own", "lexical"],
                        "description": "Sibling sort order (defaults to \"mtime_desc_propagated\")."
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
        let input: WorkspaceTreeInput =
            serde_json::from_value(arguments.clone()).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid tree arguments: {error}"))
            })?;
        let root_handle = resolve_root_handle(input.root_handle.clone())?;
        let subpath = match input.path.as_deref() {
            None => None,
            Some(raw) => {
                let parsed = RelativeResourcePath::parse(raw)?;
                (!parsed.is_root()).then_some(parsed)
            }
        };
        let config = self.resolve_config(&input);
        let validated = ValidatedTreeConfig::from_config(&config)?;

        Ok(vec![CapabilitySpec::FsRead {
            root_handle,
            subpath,
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: validated.max_depth > 1,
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
                "tree cancelled before execution".into(),
            ));
        }

        let input: WorkspaceTreeInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
            SdkError::InvalidArgument(format!("invalid tree arguments: {error}"))
        })?;

        let root_handle = resolve_root_handle(input.root_handle.clone())?;
        let relative_path = match input.path.as_deref() {
            None => RelativeResourcePath::root(),
            Some(raw) => RelativeResourcePath::parse(raw)?,
        };
        let config = self.resolve_config(&input);
        let validated = ValidatedTreeConfig::from_config(&config)?;
        let EpochSnapshot {
            lease_epoch,
            policy_epoch,
            capability_epoch,
        } = EpochSnapshot::from_invocation(&invocation);
        let broker_req = BrokeredWorkspaceTreeRequest {
            root_handle: root_handle.clone(),
            relative_path: relative_path.clone(),
            lease_epoch,
            policy_epoch,
            capability_epoch,
        };

        let scope_display = if relative_path.is_root() {
            "."
        } else {
            relative_path.as_str()
        };

        ctx.progress
            .emit(
                format!("building workspace tree under `{scope_display}`"),
                None,
                None,
            )
            .await?;

        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "tree cancelled before traversal".into(),
            ));
        }

        enforce_tree_grants(&invocation, &root_handle, &relative_path, &validated)?;

        let registered_local = self.confined_roots.get(&root_handle);
        let tree = match registered_local {
            Some(local) if local.mode == ConfinedRootMode::Direct || validated.max_depth <= 1 => {
                authorize_local_tree(&ctx, &broker_req).await?;
                run_local_confined_tree(&ctx, &local.dir, &broker_req, &validated).await?
            }
            Some(local) => {
                // `FallbackWhenUnsupported` with `max_depth > 1`: hit `HostCapProxy::fs_glob`
                // first so broker policy denials and stale fencing epochs are never bypassed
                // (`R13`, `B3`, `CS-34`).
                if let Some(built) = try_broker_glob_tree(
                    &ctx,
                    &broker_req,
                    &validated,
                    &invocation.granted_capabilities,
                )
                .await?
                {
                    built
                } else {
                    authorize_local_tree(&ctx, &broker_req).await?;
                    run_local_confined_tree(&ctx, &local.dir, &broker_req, &validated).await?
                }
            }
            None => {
                run_broker_tree(
                    &ctx,
                    &broker_req,
                    &validated,
                    &invocation.granted_capabilities,
                )
                .await?
            }
        };

        ctx.progress
            .emit(
                format!(
                    "built workspace tree with {} entries under `{scope_display}`",
                    tree.total_entries
                ),
                Some(tree.total_entries as u64),
                None,
            )
            .await?;

        let mut flat_entries = Vec::with_capacity(tree.total_entries.min(MAX_DETAILS_JSON_ENTRIES));
        flatten_tree_entries(&tree.root, MAX_DETAILS_JSON_ENTRIES, &mut flat_entries);
        let details_entries_truncated = tree.total_entries > flat_entries.len();

        let details_json = serde_json::json!({
            "path": relative_path.as_str(),
            "root_label": tree.root_label,
            "max_depth": tree.max_depth,
            "total_entries": tree.total_entries,
            "discovered_entries": tree.discovered_entries,
            "total_lines": tree.total_lines,
            "rendered_bytes": tree.rendered_bytes,
            "truncated": tree.truncated,
            "truncation_reasons": tree.truncation_reasons,
            "ranked_by_mtime": tree.ranked_by_mtime,
            "include_hidden": validated.include_hidden,
            "respect_gitignore": validated.respect_gitignore,
            "use_default_ignores": validated.use_default_ignores,
            "render_style": tree.render_style,
            "details_entries_truncated": details_entries_truncated,
            "entries": flat_entries,
        });

        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text {
                text: tree.rendered,
            }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

fn flatten_tree_entries(node: &WorkspaceTreeNode, cap: usize, out: &mut Vec<serde_json::Value>) {
    for child in &node.children {
        if out.len() >= cap {
            return;
        }
        let mut obj = serde_json::json!({
            "path": child.relative_path,
            "kind": child.kind,
            "byte_size": child.byte_size,
            "depth": child.depth,
            "depth_limited": child.depth_limited,
            "omitted_children": child.omitted_children,
        });
        if let (Some(mtime), Some(map)) = (child.modified_unix_ms, obj.as_object_mut()) {
            map.insert(
                "modified_unix_ms".to_owned(),
                serde_json::Value::Number(mtime.into()),
            );
        }
        out.push(obj);
        if !child.children.is_empty() && out.len() < cap {
            flatten_tree_entries(child, cap, out);
        }
    }
}

fn enforce_tree_grants(
    invocation: &ToolInvocation,
    root_handle: &ResourceHandleId,
    relative_path: &RelativeResourcePath,
    validated: &ValidatedTreeConfig,
) -> Result<(), SdkError> {
    if !invocation.granted_capabilities.is_empty() {
        let authorized = if validated.max_depth <= 1 {
            authorize_fs_list(&invocation.granted_capabilities, root_handle, relative_path)
        } else {
            authorize_fs_glob(
                &invocation.granted_capabilities,
                root_handle,
                relative_path,
                true,
            )
        };
        if !authorized {
            return Err(SdkError::CapabilityDenied(format!(
                "tree under `{}` on root `{root_handle}` denied by granted capabilities",
                relative_path.as_str()
            )));
        }
    }
    Ok(())
}

async fn authorize_local_tree(
    ctx: &ToolExecutionContext,
    req: &BrokeredWorkspaceTreeRequest,
) -> Result<(), SdkError> {
    ctx.host_caps
        .fs_list(HostFsListRequest {
            root_handle: req.root_handle.clone(),
            relative_path: req.relative_path.clone(),
            max_entries: 1,
            lease_epoch: req.lease_epoch,
            policy_epoch: req.policy_epoch,
            capability_epoch: req.capability_epoch,
        })
        .await
        .map(|_| ())
}

async fn run_local_confined_tree(
    ctx: &ToolExecutionContext,
    safe_dir: &SafeDir,
    req: &BrokeredWorkspaceTreeRequest,
    validated: &ValidatedTreeConfig,
) -> Result<WorkspaceTree, SdkError> {
    validate_safe_dir_scope(safe_dir, &req.relative_path)?;
    let scope_depth = if req.relative_path.is_root() {
        0
    } else {
        req.relative_path.segments().count()
    };
    let root_label = if req.relative_path.is_root() {
        ".".to_owned()
    } else {
        req.relative_path.as_str().to_owned()
    };

    let walk_include_hidden = validated.walk_include_hidden(&req.relative_path);
    let walk_excludes = validated.walk_exclude_patterns(&req.relative_path);

    if validated.max_depth == 0 {
        let probe_report = walk_confined_authorized(
            ctx,
            safe_dir,
            &AuthorizedWalkParams {
                root_handle: &req.root_handle,
                scope_dir: &req.relative_path,
                exclude_patterns: &walk_excludes,
                include_hidden: walk_include_hidden,
                respect_gitignore: validated.respect_gitignore,
                max_entries: scope_depth.saturating_add(64),
                max_depth_below_scope: Some(1),
                epochs: req.epochs(),
            },
        )
        .await?;
        let has_visible_children = probe_report.entries.iter().any(|entry| {
            let Some(rel) = strip_scope_prefix(&req.relative_path, &entry.rel_path) else {
                return false;
            };
            if !validated.include_hidden && has_hidden_component(rel) {
                return false;
            }
            let kind = WorkspaceTreeEntryKind::from_walk_kind(entry.file_type);
            !validated.is_excluded(rel, kind)
        });
        let walk_hit_max_depth = has_visible_children
            || (scope_depth >= DEFAULT_WALK_MAX_DEPTH
                && probe_report.limit_reason == Some(WalkLimitReason::MaxDepth));
        let walk_hit_max_entries = !has_visible_children
            && matches!(
                probe_report.limit_reason,
                Some(WalkLimitReason::MaxEntries | WalkLimitReason::MaxScannedEntries)
            );
        return Ok(assemble_workspace_tree(
            RawTreeInput {
                root_label,
                entries: Vec::new(),
                walk_hit_max_depth,
                walk_hit_max_entries,
                broker_truncated: false,
                depth_limited_dirs: BTreeSet::new(),
            },
            validated,
        ));
    }

    let report = walk_confined_authorized(
        ctx,
        safe_dir,
        &AuthorizedWalkParams {
            root_handle: &req.root_handle,
            scope_dir: &req.relative_path,
            exclude_patterns: &walk_excludes,
            include_hidden: walk_include_hidden,
            respect_gitignore: validated.respect_gitignore,
            max_entries: MAX_TREE_WALK_SCAN_ENTRIES,
            max_depth_below_scope: Some(validated.max_depth),
            epochs: req.epochs(),
        },
    )
    .await?;

    let raw_input = raw_input_from_walk_report(&report, &req.relative_path, root_label, validated);
    Ok(assemble_workspace_tree(raw_input, validated))
}
