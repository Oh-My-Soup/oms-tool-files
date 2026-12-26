//! `HostCapProxy`-mediated confined workspace tree builder (`build_workspace_tree_via_broker`).
//!
//! Strictly operates over [`oms_sdk::HostCapProxy`] callbacks with zero direct filesystem access
//! (`R13`). Prefers `fs_glob` + bounded `fs_stat` mtime enrichment, falling back to a bounded
//! recursive `fs_list` traversal only when the active broker reports `fs_glob` unsupported.

use std::collections::BTreeSet;

use oms_contracts::{
    CapabilityEpoch, CapabilitySpec, LeaseEpoch, PolicyEpoch, RelativeResourcePath,
    ResourceHandleId,
};
use oms_platform_fs_safe::glob_match;
use oms_sdk::{
    HostFsGlobRequest, HostFsListRequest, HostFsReadRequest, HostFsStatRequest, SdkError,
    ToolExecutionContext,
    fs_grant::{authorize_fs_list, authorize_fs_read, authorize_fs_stat},
};

use crate::{
    glob::{is_fs_glob_unsupported, is_fs_stat_unsupported},
    glob_filter::{MAX_GLOB_PATTERN_BYTES, has_hidden_component, strip_scope_prefix},
    workspace_tree::{
        MAX_TREE_WALK_SCAN_ENTRIES, RawTreeEntry, RawTreeInput, ValidatedTreeConfig, WorkspaceTree,
        WorkspaceTreeConfig, WorkspaceTreeEntryKind,
    },
    workspace_tree_assemble::assemble_workspace_tree,
};

/// Maximum entries fetched from a single broker `fs_glob` call (`CS-37`).
const BROKER_TREE_GLOB_FETCH_CAP: u32 = 4_000;

/// Maximum broker `fs_stat` calls issued to enrich mtimes in brokered tree mode (`CS-37`).
const MAX_TREE_STAT_ENRICH_ENTRIES: usize = 512;

/// Maximum broker `fs_list` calls issued in `fs_list`-only recursive broker fallback (`CS-37`).
const MAX_TREE_BROKER_LIST_CALLS: usize = 256;

/// Maximum entries requested per directory in `fs_list`-only broker fallback (`CS-37`).
const BROKER_LIST_PER_DIR_CAP: u32 = 1_024;

/// Maximum bytes read from a `.gitignore` file in `fs_list`-only broker fallback (`CS-37`).
const MAX_BROKER_GITIGNORE_BYTES: u32 = 64 * 1024;

/// Maximum stacked `.gitignore` rules retained during `fs_list`-only broker fallback (`CS-37`).
const MAX_BROKER_GITIGNORE_RULES: usize = 1_024;

/// Request parameters for [`build_workspace_tree_via_broker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokeredWorkspaceTreeRequest {
    /// Authorized host root directory handle.
    pub root_handle: ResourceHandleId,
    /// Relative subdirectory beneath `root_handle` (`RelativeResourcePath::root()` for root).
    pub relative_path: RelativeResourcePath,
    /// Fencing lease epoch revalidated by the broker.
    pub lease_epoch: LeaseEpoch,
    /// Fencing policy epoch revalidated by the broker.
    pub policy_epoch: PolicyEpoch,
    /// Fencing capability epoch revalidated by the broker.
    pub capability_epoch: CapabilityEpoch,
}

impl BrokeredWorkspaceTreeRequest {
    /// Create a request anchored at the root of `root_handle` with initial fencing epochs.
    pub fn at_root(root_handle: ResourceHandleId) -> Self {
        Self {
            root_handle,
            relative_path: RelativeResourcePath::root(),
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }
    }

    pub(crate) const fn epochs(&self) -> (LeaseEpoch, PolicyEpoch, CapabilityEpoch) {
        (self.lease_epoch, self.policy_epoch, self.capability_epoch)
    }
}

/// Build a confined, mtime-prioritized recursive [`WorkspaceTree`] strictly through an
/// authorized [`oms_sdk::HostCapProxy`] without direct filesystem access (`R13`).
///
/// For `max_depth <= 1`, performs a single non-recursive `HostCapProxy::fs_list` (plus bounded
/// `fs_stat` mtime enrichment for immediate children) so shallow trees never trigger recursive
/// `fs_glob` traversal or require `allow_subdirectories`. For `max_depth > 1`, prefers
/// `HostCapProxy::fs_glob` (with bounded `fs_stat` mtime enrichment), falling back to a bounded
/// recursive `fs_list` traversal only when the proxy explicitly reports `fs_glob` unsupported.
/// Never swallows broker policy denials or stale fencing epochs (`CS-34`).
pub async fn build_workspace_tree_via_broker(
    ctx: &ToolExecutionContext,
    req: &BrokeredWorkspaceTreeRequest,
    config: &WorkspaceTreeConfig,
) -> Result<WorkspaceTree, SdkError> {
    if ctx.cancel.is_cancelled() {
        return Err(SdkError::Cancelled(
            "workspace tree build cancelled before execution".into(),
        ));
    }
    let validated = ValidatedTreeConfig::from_config(config)?;
    run_broker_tree(ctx, req, &validated, &[]).await
}

pub(crate) async fn run_broker_tree(
    ctx: &ToolExecutionContext,
    req: &BrokeredWorkspaceTreeRequest,
    validated: &ValidatedTreeConfig,
    granted_capabilities: &[CapabilitySpec],
) -> Result<WorkspaceTree, SdkError> {
    if validated.max_depth <= 1 {
        return run_broker_list_tree(ctx, req, validated, granted_capabilities).await;
    }
    match try_broker_glob_tree(ctx, req, validated, granted_capabilities).await? {
        Some(tree) => Ok(tree),
        None => run_broker_list_tree(ctx, req, validated, granted_capabilities).await,
    }
}

pub(crate) async fn try_broker_glob_tree(
    ctx: &ToolExecutionContext,
    req: &BrokeredWorkspaceTreeRequest,
    validated: &ValidatedTreeConfig,
    granted_capabilities: &[CapabilitySpec],
) -> Result<Option<WorkspaceTree>, SdkError> {
    if validated.max_depth <= 1 {
        return run_broker_list_tree(ctx, req, validated, granted_capabilities)
            .await
            .map(Some);
    }

    let fetch_limit = if validated.respect_gitignore {
        BROKER_TREE_GLOB_FETCH_CAP
    } else {
        1
    };

    let resp = match ctx
        .host_caps
        .fs_glob(HostFsGlobRequest {
            root_handle: req.root_handle.clone(),
            relative_path: req.relative_path.clone(),
            pattern: "**/*".to_owned(),
            max_results: fetch_limit,
            include_hidden: validated.walk_include_hidden(&req.relative_path),
            lease_epoch: req.lease_epoch,
            policy_epoch: req.policy_epoch,
            capability_epoch: req.capability_epoch,
        })
        .await
    {
        Ok(resp) => resp,
        Err(err) if is_fs_glob_unsupported(&err) => return Ok(None),
        Err(err) => return Err(err),
    };

    if !validated.respect_gitignore {
        return Err(SdkError::InvalidArgument(
            "tree `respect_gitignore: false` is not supported when the active broker handles `fs_glob` because HostFsGlobRequest enforces `.gitignore` rules; omit `respect_gitignore` or register a direct confined root"
                .into(),
        ));
    }

    if !req.relative_path.is_root() {
        validate_broker_scope_dir(ctx, req, granted_capabilities).await?;
    }

    let mut entries = Vec::new();
    let mut seen_paths = BTreeSet::new();
    let mut walk_hit_max_depth = false;
    let mut depth_limited_dirs = BTreeSet::new();

    for entry in resp.entries {
        let Some(rel_under_scope) =
            strip_scope_prefix(&req.relative_path, entry.relative_path.as_str())
        else {
            continue;
        };
        if !validated.include_hidden && has_hidden_component(rel_under_scope) {
            continue;
        }
        let kind = WorkspaceTreeEntryKind::from_host_kind(entry.kind);
        if validated.is_excluded(rel_under_scope, kind) {
            continue;
        }
        let depth = rel_under_scope.split('/').count();
        if depth > validated.max_depth {
            walk_hit_max_depth = true;
            if let Some(ancestor) = ancestor_at_depth(rel_under_scope, validated.max_depth) {
                depth_limited_dirs.insert(ancestor.to_owned());
            }
            continue;
        }
        seen_paths.insert(rel_under_scope.to_owned());
        entries.push(RawTreeEntry {
            rel_path: rel_under_scope.to_owned(),
            kind,
            byte_size: if kind == WorkspaceTreeEntryKind::File {
                entry.byte_size
            } else {
                0
            },
            modified_unix_ms: None,
        });
    }

    for dir_path in &depth_limited_dirs {
        if !seen_paths.contains(dir_path) {
            entries.push(RawTreeEntry {
                rel_path: dir_path.clone(),
                kind: WorkspaceTreeEntryKind::Directory,
                byte_size: 0,
                modified_unix_ms: None,
            });
        }
    }

    enrich_entries_via_fs_stat(ctx, req, &mut entries, granted_capabilities).await?;

    let root_label = if req.relative_path.is_root() {
        ".".to_owned()
    } else {
        req.relative_path.as_str().to_owned()
    };

    Ok(Some(assemble_workspace_tree(
        RawTreeInput {
            root_label,
            entries,
            walk_hit_max_depth,
            walk_hit_max_entries: false,
            broker_truncated: resp.truncated,
            depth_limited_dirs,
        },
        validated,
    )))
}

async fn validate_broker_scope_dir(
    ctx: &ToolExecutionContext,
    req: &BrokeredWorkspaceTreeRequest,
    granted_capabilities: &[CapabilitySpec],
) -> Result<(), SdkError> {
    if ctx.cancel.is_cancelled() {
        return Err(SdkError::Cancelled(
            "tree cancelled during broker scope validation".into(),
        ));
    }
    if !granted_capabilities.is_empty()
        && !authorize_fs_list(granted_capabilities, &req.root_handle, &req.relative_path)
    {
        return Err(SdkError::CapabilityDenied(format!(
            "tree scope directory `{}` on root `{}` denied by granted capabilities",
            req.relative_path.as_str(),
            req.root_handle
        )));
    }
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

struct BrokerListFrame {
    scope_rel: String,
    full_rel: RelativeResourcePath,
    depth: usize,
    prev_gitignore_len: usize,
}

async fn run_broker_list_tree(
    ctx: &ToolExecutionContext,
    req: &BrokeredWorkspaceTreeRequest,
    validated: &ValidatedTreeConfig,
    granted_capabilities: &[CapabilitySpec],
) -> Result<WorkspaceTree, SdkError> {
    let mut entries = Vec::new();
    let mut depth_limited_dirs = BTreeSet::new();
    let mut walk_hit_max_depth = false;
    let mut walk_hit_max_entries = false;
    let mut broker_truncated = false;
    let mut list_calls: usize = 0;

    let mut gitignore_rules: Vec<SimpleGitignoreRule> = Vec::new();
    let scope_gitignored = if validated.respect_gitignore && !req.relative_path.is_root() {
        load_ancestor_broker_gitignore_rules(ctx, req, granted_capabilities, &mut gitignore_rules)
            .await?
    } else {
        false
    };
    let ancestor_gitignore_len = gitignore_rules.len();
    let mut stack = vec![BrokerListFrame {
        scope_rel: String::new(),
        full_rel: req.relative_path.clone(),
        depth: 0,
        prev_gitignore_len: ancestor_gitignore_len,
    }];

    while let Some(frame) = stack.pop() {
        gitignore_rules.truncate(frame.prev_gitignore_len);
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "tree cancelled during broker directory listing".into(),
            ));
        }
        if list_calls >= MAX_TREE_BROKER_LIST_CALLS {
            broker_truncated = true;
            break;
        }
        if !granted_capabilities.is_empty()
            && !authorize_fs_list(granted_capabilities, &req.root_handle, &frame.full_rel)
        {
            return Err(SdkError::CapabilityDenied(format!(
                "tree directory listing `{}` on root `{}` denied by granted capabilities",
                frame.full_rel.as_str(),
                req.root_handle
            )));
        }
        list_calls = list_calls.saturating_add(1);

        let resp = ctx
            .host_caps
            .fs_list(HostFsListRequest {
                root_handle: req.root_handle.clone(),
                relative_path: frame.full_rel.clone(),
                max_entries: BROKER_LIST_PER_DIR_CAP,
                lease_epoch: req.lease_epoch,
                policy_epoch: req.policy_epoch,
                capability_epoch: req.capability_epoch,
            })
            .await?;

        if scope_gitignored {
            break;
        }

        if resp.truncated {
            broker_truncated = true;
        }

        if validated.respect_gitignore
            && resp
                .entries
                .iter()
                .any(|entry| !entry.is_dir && entry.name == ".gitignore")
        {
            load_broker_gitignore_rules(
                ctx,
                req,
                &frame.full_rel,
                granted_capabilities,
                &mut gitignore_rules,
            )
            .await?;
        }

        let child_depth = frame.depth.saturating_add(1);
        let rules_len_for_children = gitignore_rules.len();
        let mut child_dirs = Vec::new();

        for dir_entry in resp.entries {
            if dir_entry.name.is_empty()
                || dir_entry.name == "."
                || dir_entry.name == ".."
                || dir_entry
                    .name
                    .bytes()
                    .any(|byte| matches!(byte, b'/' | b'\\' | 0))
            {
                continue;
            }
            if !validated.include_hidden && dir_entry.name.starts_with('.') {
                continue;
            }
            if validated.respect_gitignore && dir_entry.name == ".git" {
                continue;
            }
            let rel_under_scope = if frame.scope_rel.is_empty() {
                dir_entry.name.clone()
            } else {
                format!("{}/{}", frame.scope_rel, dir_entry.name)
            };
            let full_entry_rel = if req.relative_path.is_root() {
                rel_under_scope.clone()
            } else {
                format!("{}/{rel_under_scope}", req.relative_path.as_str())
            };
            let kind = if dir_entry.is_dir {
                WorkspaceTreeEntryKind::Directory
            } else {
                WorkspaceTreeEntryKind::File
            };
            if validated.is_excluded(&rel_under_scope, kind) {
                continue;
            }
            if validated.respect_gitignore
                && is_gitignored(
                    &gitignore_rules,
                    &full_entry_rel,
                    &dir_entry.name,
                    dir_entry.is_dir,
                )
            {
                continue;
            }

            if validated.max_depth == 0 {
                walk_hit_max_depth = true;
                break;
            }

            if entries.len() >= MAX_TREE_WALK_SCAN_ENTRIES {
                walk_hit_max_entries = true;
                break;
            }

            entries.push(RawTreeEntry {
                rel_path: rel_under_scope.clone(),
                kind,
                byte_size: if dir_entry.is_dir {
                    0
                } else {
                    dir_entry.byte_size
                },
                modified_unix_ms: None,
            });

            if dir_entry.is_dir {
                if child_depth >= validated.max_depth {
                    walk_hit_max_depth = true;
                    depth_limited_dirs.insert(rel_under_scope);
                } else if let Ok(full_child) = RelativeResourcePath::parse(&full_entry_rel) {
                    child_dirs.push(BrokerListFrame {
                        scope_rel: rel_under_scope,
                        full_rel: full_child,
                        depth: child_depth,
                        prev_gitignore_len: rules_len_for_children,
                    });
                }
            }
        }

        if walk_hit_max_entries || validated.max_depth == 0 {
            break;
        }
        // Push in reverse so lexical DFS pops in ascending order.
        for child_frame in child_dirs.into_iter().rev() {
            stack.push(child_frame);
        }
    }

    enrich_entries_via_fs_stat(ctx, req, &mut entries, granted_capabilities).await?;

    let root_label = if req.relative_path.is_root() {
        ".".to_owned()
    } else {
        req.relative_path.as_str().to_owned()
    };

    Ok(assemble_workspace_tree(
        RawTreeInput {
            root_label,
            entries,
            walk_hit_max_depth,
            walk_hit_max_entries,
            broker_truncated,
            depth_limited_dirs,
        },
        validated,
    ))
}

async fn enrich_entries_via_fs_stat(
    ctx: &ToolExecutionContext,
    req: &BrokeredWorkspaceTreeRequest,
    entries: &mut [RawTreeEntry],
    granted_capabilities: &[CapabilitySpec],
) -> Result<(), SdkError> {
    let stat_limit = entries.len().min(MAX_TREE_STAT_ENRICH_ENTRIES);
    for entry in entries.iter_mut().take(stat_limit) {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "tree cancelled during mtime stat enrichment".into(),
            ));
        }
        let full_path_str = if req.relative_path.is_root() {
            entry.rel_path.clone()
        } else {
            format!("{}/{}", req.relative_path.as_str(), entry.rel_path)
        };
        let Ok(rel_path) = RelativeResourcePath::parse(&full_path_str) else {
            continue;
        };
        if !granted_capabilities.is_empty()
            && !authorize_fs_stat(granted_capabilities, &req.root_handle, &rel_path)
        {
            continue;
        }
        match ctx
            .host_caps
            .fs_stat(HostFsStatRequest {
                root_handle: req.root_handle.clone(),
                relative_path: rel_path,
                lease_epoch: req.lease_epoch,
                policy_epoch: req.policy_epoch,
                capability_epoch: req.capability_epoch,
            })
            .await
        {
            Ok(stat) => {
                if let Some(mtime) = stat.modified_unix_ms {
                    entry.modified_unix_ms = Some(mtime);
                }
                if let Some(kind) = stat.kind {
                    entry.kind = WorkspaceTreeEntryKind::from_host_kind(kind);
                    if entry.kind != WorkspaceTreeEntryKind::File {
                        entry.byte_size = 0;
                    }
                }
            }
            Err(SdkError::StaleEpoch(msg)) => return Err(SdkError::StaleEpoch(msg)),
            Err(SdkError::Cancelled(msg)) => return Err(SdkError::Cancelled(msg)),
            Err(err) if is_fs_stat_unsupported(&err) => break,
            Err(_) => {}
        }
    }
    Ok(())
}

fn ancestor_at_depth(rel_path: &str, depth: usize) -> Option<&str> {
    if depth == 0 {
        return None;
    }
    let mut seen: usize = 0;
    for (idx, ch) in rel_path.char_indices() {
        if ch == '/' {
            seen = seen.saturating_add(1);
            if seen == depth {
                return rel_path.get(..idx);
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
struct SimpleGitignoreRule {
    negated: bool,
    dir_only: bool,
    match_basename: bool,
    base_prefix: Option<String>,
    pattern: String,
}

impl SimpleGitignoreRule {
    fn parse(raw: &str, base_prefix: Option<&str>) -> Option<Self> {
        let trimmed = raw.trim_end_matches('\r').trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            return None;
        }
        let (negated, after_bang) = match trimmed.strip_prefix('!') {
            Some(rest) if !rest.is_empty() => (true, rest),
            Some(_) => return None,
            None => (false, trimmed),
        };
        let (dir_only, after_slash) = match after_bang.strip_suffix('/') {
            Some(rest) if !rest.is_empty() => (true, rest),
            Some(_) => return None,
            None => (false, after_bang),
        };
        let (anchored, core) = match after_slash.strip_prefix('/') {
            Some(rest) if !rest.is_empty() => (true, rest),
            Some(_) => return None,
            None => (false, after_slash),
        };
        // `oms_platform_fs_safe::glob_match` treats a leading `!` as match negation, whereas
        // `.gitignore` negation was already stripped above; escape any remaining leading `!` so
        // patterns like `/!README.md` or `!!secret.env` match a literal `!` (`CS-34`, `CS-85`).
        let pattern = if core.starts_with('!') {
            format!("\\{core}")
        } else {
            core.to_owned()
        };
        if pattern.len() > MAX_GLOB_PATTERN_BYTES {
            return None;
        }
        let match_basename = !anchored && !core.contains('/');
        Some(Self {
            negated,
            dir_only,
            match_basename,
            base_prefix: base_prefix
                .filter(|pref| !pref.is_empty())
                .map(str::to_owned),
            pattern,
        })
    }

    fn matches(&self, rel_path: &str, basename: &str, is_dir: bool) -> bool {
        if self.dir_only && !is_dir {
            return false;
        }
        let scoped = match self.base_prefix.as_deref() {
            Some(prefix) => {
                let Some(rest) = rel_path
                    .strip_prefix(prefix)
                    .and_then(|tail| tail.strip_prefix('/'))
                else {
                    return false;
                };
                rest
            }
            None => rel_path,
        };
        if self.match_basename {
            glob_match(&self.pattern, basename)
        } else {
            glob_match(&self.pattern, scoped)
        }
    }
}

/// Load `.gitignore` files from workspace root and each strict ancestor directory above
/// `req.relative_path`, returning `Ok(true)` if an ancestor `.gitignore` ignores `req.relative_path`
/// itself or one of its ancestor directories.
async fn load_ancestor_broker_gitignore_rules(
    ctx: &ToolExecutionContext,
    req: &BrokeredWorkspaceTreeRequest,
    granted_capabilities: &[CapabilitySpec],
    out_rules: &mut Vec<SimpleGitignoreRule>,
) -> Result<bool, SdkError> {
    let mut ancestor_prefix = String::new();
    for segment in req.relative_path.segments() {
        load_ancestor_gitignore_file(ctx, req, &ancestor_prefix, granted_capabilities, out_rules)
            .await?;
        let next_dir = if ancestor_prefix.is_empty() {
            segment.to_owned()
        } else {
            format!("{ancestor_prefix}/{segment}")
        };
        if is_gitignored(out_rules, &next_dir, segment, true) {
            return Ok(true);
        }
        ancestor_prefix = next_dir;
    }
    Ok(false)
}

async fn load_ancestor_gitignore_file(
    ctx: &ToolExecutionContext,
    req: &BrokeredWorkspaceTreeRequest,
    dir_full_rel: &str,
    granted_capabilities: &[CapabilitySpec],
    out_rules: &mut Vec<SimpleGitignoreRule>,
) -> Result<(), SdkError> {
    if out_rules.len() >= MAX_BROKER_GITIGNORE_RULES {
        return Ok(());
    }
    if ctx.cancel.is_cancelled() {
        return Err(SdkError::Cancelled(
            "tree cancelled while loading ancestor `.gitignore` rules".into(),
        ));
    }
    let gitignore_str = if dir_full_rel.is_empty() {
        ".gitignore".to_owned()
    } else {
        format!("{dir_full_rel}/.gitignore")
    };
    let Ok(gitignore_path) = RelativeResourcePath::parse(&gitignore_str) else {
        return Ok(());
    };
    if !granted_capabilities.is_empty()
        && !authorize_fs_read(
            granted_capabilities,
            &req.root_handle,
            &gitignore_path,
            u64::from(MAX_BROKER_GITIGNORE_BYTES),
        )
    {
        return Ok(());
    }

    let resp = match ctx
        .host_caps
        .fs_read(HostFsReadRequest {
            root_handle: req.root_handle.clone(),
            relative_path: gitignore_path,
            offset: 0,
            max_bytes: MAX_BROKER_GITIGNORE_BYTES,
            lease_epoch: req.lease_epoch,
            policy_epoch: req.policy_epoch,
            capability_epoch: req.capability_epoch,
        })
        .await
    {
        Ok(resp) => resp,
        Err(SdkError::NotFound(_) | SdkError::CapabilityDenied(_)) => return Ok(()),
        Err(err) => return Err(err),
    };

    let Ok(text) = std::str::from_utf8(&resp.content) else {
        return Ok(());
    };
    let prefix_opt = (!dir_full_rel.is_empty()).then_some(dir_full_rel);
    for line in text.lines() {
        if out_rules.len() >= MAX_BROKER_GITIGNORE_RULES {
            break;
        }
        if let Some(rule) = SimpleGitignoreRule::parse(line, prefix_opt) {
            out_rules.push(rule);
        }
    }
    Ok(())
}

async fn load_broker_gitignore_rules(
    ctx: &ToolExecutionContext,
    req: &BrokeredWorkspaceTreeRequest,
    dir_full_rel: &RelativeResourcePath,
    granted_capabilities: &[CapabilitySpec],
    out_rules: &mut Vec<SimpleGitignoreRule>,
) -> Result<(), SdkError> {
    if out_rules.len() >= MAX_BROKER_GITIGNORE_RULES {
        return Ok(());
    }
    let gitignore_str = if dir_full_rel.is_root() {
        ".gitignore".to_owned()
    } else {
        format!("{}/.gitignore", dir_full_rel.as_str())
    };
    let Ok(gitignore_path) = RelativeResourcePath::parse(&gitignore_str) else {
        return Ok(());
    };
    if !granted_capabilities.is_empty()
        && !authorize_fs_read(
            granted_capabilities,
            &req.root_handle,
            &gitignore_path,
            u64::from(MAX_BROKER_GITIGNORE_BYTES),
        )
    {
        return Err(SdkError::CapabilityDenied(format!(
            "tree `.gitignore` read `{}` on root `{}` denied by granted capabilities",
            gitignore_path.as_str(),
            req.root_handle
        )));
    }

    let resp = match ctx
        .host_caps
        .fs_read(HostFsReadRequest {
            root_handle: req.root_handle.clone(),
            relative_path: gitignore_path,
            offset: 0,
            max_bytes: MAX_BROKER_GITIGNORE_BYTES,
            lease_epoch: req.lease_epoch,
            policy_epoch: req.policy_epoch,
            capability_epoch: req.capability_epoch,
        })
        .await
    {
        Ok(resp) => resp,
        Err(SdkError::NotFound(_)) => return Ok(()),
        Err(err) => return Err(err),
    };

    let Ok(text) = std::str::from_utf8(&resp.content) else {
        return Ok(());
    };
    let prefix_opt = (!dir_full_rel.is_root()).then_some(dir_full_rel.as_str());
    for line in text.lines() {
        if out_rules.len() >= MAX_BROKER_GITIGNORE_RULES {
            break;
        }
        if let Some(rule) = SimpleGitignoreRule::parse(line, prefix_opt) {
            out_rules.push(rule);
        }
    }
    Ok(())
}

fn is_gitignored(
    rules: &[SimpleGitignoreRule],
    rel_path: &str,
    basename: &str,
    is_dir: bool,
) -> bool {
    let mut ignored = false;
    for rule in rules {
        if rule.matches(rel_path, basename, is_dir) {
            ignored = !rule.negated;
        }
    }
    ignored
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };

    use async_trait::async_trait;
    use oms_contracts::{FsConstraints, LogicalCallId};
    use oms_sdk::{
        CancelSignal, EarlierSettled, HostCapProxy, HostFsGlobResponse, HostFsListResponse,
        HostFsReadResponse, ProgressReporter,
    };

    use super::*;

    struct ScopeCheckStubBroker {
        list_calls: AtomicU64,
        glob_error: Option<SdkError>,
        list_error: Option<SdkError>,
    }

    impl ScopeCheckStubBroker {
        fn new() -> Self {
            Self {
                list_calls: AtomicU64::new(0),
                glob_error: None,
                list_error: None,
            }
        }
    }

    #[async_trait]
    impl HostCapProxy for ScopeCheckStubBroker {
        async fn fs_read(&self, _req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
            Err(SdkError::CapabilityDenied("unused".into()))
        }

        async fn fs_list(&self, _req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
            self.list_calls.fetch_add(1, Ordering::Relaxed);
            if let Some(ref err) = self.list_error {
                return Err(err.clone());
            }
            Ok(HostFsListResponse {
                entries: Vec::new(),
                truncated: false,
            })
        }

        async fn fs_glob(&self, _req: HostFsGlobRequest) -> Result<HostFsGlobResponse, SdkError> {
            if let Some(ref err) = self.glob_error {
                return Err(err.clone());
            }
            Ok(HostFsGlobResponse {
                entries: Vec::new(),
                truncated: false,
                skipped_entries: 0,
            })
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

    #[tokio::test]
    async fn try_broker_glob_tree_enforces_authorize_fs_list_and_isolates_unsupported_glob() {
        let root_handle = ResourceHandleId::new("workspace").unwrap();
        let req = BrokeredWorkspaceTreeRequest {
            root_handle: root_handle.clone(),
            relative_path: RelativeResourcePath::parse("src").unwrap(),
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        };
        let validated = ValidatedTreeConfig::from_config(&WorkspaceTreeConfig::default()).unwrap();

        // Non-empty grants denying `fs_list` on `src` must fail closed before calling `fs_list`.
        let root_only_grant = vec![CapabilitySpec::FsRead {
            root_handle: root_handle.clone(),
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: false,
                allowed_extensions: Vec::new(),
            },
        }];
        let stub = Arc::new(ScopeCheckStubBroker::new());
        let denied =
            try_broker_glob_tree(&make_ctx(stub.clone()), &req, &validated, &root_only_grant)
                .await
                .expect_err("disallowed scope grant must fail closed");
        assert!(matches!(denied, SdkError::CapabilityDenied(_)));
        assert_eq!(stub.list_calls.load(Ordering::Relaxed), 0);

        // Matching scoped grant authorizes the `fs_list` scope validation call.
        let scoped_grant = vec![CapabilitySpec::FsRead {
            root_handle,
            subpath: Some(RelativeResourcePath::parse("src").unwrap()),
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        }];
        let ok = try_broker_glob_tree(&make_ctx(stub.clone()), &req, &validated, &scoped_grant)
            .await
            .expect("matching scoped grant must succeed");
        assert!(ok.is_some());
        assert_eq!(stub.list_calls.load(Ordering::Relaxed), 1);

        // Unsupported `fs_glob` returns `Ok(None)` without calling `fs_list`.
        let mut unsupported_broker = ScopeCheckStubBroker::new();
        unsupported_broker.glob_error = Some(SdkError::CapabilityDenied(
            "fs_glob is not supported by this broker".into(),
        ));
        let unsupported_broker = Arc::new(unsupported_broker);
        let fallback =
            try_broker_glob_tree(&make_ctx(unsupported_broker.clone()), &req, &validated, &[])
                .await
                .expect("unsupported fs_glob must signal fallback via Ok(None)");
        assert!(fallback.is_none());
        assert_eq!(unsupported_broker.list_calls.load(Ordering::Relaxed), 0);

        // A post-glob `fs_list` error whose message mentions `fs_glob is not supported` must
        // propagate as `Err` rather than masquerading as an unsupported-glob fallback.
        let mut tricky_list = ScopeCheckStubBroker::new();
        tricky_list.list_error = Some(SdkError::CapabilityDenied(
            "symlink blocked: fs_glob is not supported".into(),
        ));
        let err = try_broker_glob_tree(&make_ctx(Arc::new(tricky_list)), &req, &validated, &[])
            .await
            .expect_err("post-glob fs_list error must fail closed");
        assert!(matches!(err, SdkError::CapabilityDenied(_)));
    }

    #[test]
    fn simple_gitignore_rule_treats_anchored_and_double_bang_leading_exclamation_as_literal() {
        let anchored_bang = SimpleGitignoreRule::parse("/!README.md", None).unwrap();
        assert!(!anchored_bang.negated);
        assert!(anchored_bang.matches("!README.md", "!README.md", false));
        assert!(!anchored_bang.matches("README.md", "README.md", false));
        assert!(!anchored_bang.matches("src/lib.rs", "lib.rs", false));
        assert!(!anchored_bang.matches("sub/!README.md", "!README.md", false));

        let ignore_env = SimpleGitignoreRule::parse("*.env", None).unwrap();
        let double_bang = SimpleGitignoreRule::parse("!!secret.env", None).unwrap();
        assert!(double_bang.negated);
        let rules = [ignore_env, double_bang];
        assert!(is_gitignored(&rules, "secret.env", "secret.env", false));
        assert!(is_gitignored(&rules, "other.env", "other.env", false));
        assert!(!is_gitignored(&rules, "!secret.env", "!secret.env", false));
        assert!(!is_gitignored(&rules, "keep.rs", "keep.rs", false));

        let negated_anchored = SimpleGitignoreRule::parse("!/!README.md", None).unwrap();
        let neg_rules = [anchored_bang, negated_anchored];
        assert!(!is_gitignored(
            &neg_rules,
            "!README.md",
            "!README.md",
            false
        ));
        assert!(!is_gitignored(&neg_rules, "README.md", "README.md", false));
    }
}
