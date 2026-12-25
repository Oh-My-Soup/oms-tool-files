//! Hierarchical workspace tree assembly, mtime propagation, ranking, and entry capping.

use std::{
    cmp::{Ordering, Reverse},
    collections::{BTreeMap, BTreeSet, BinaryHeap},
};

use crate::{
    workspace_tree::{
        RawTreeEntry, RawTreeInput, TreeSortOrder, TreeTruncationReason, ValidatedTreeConfig,
        WorkspaceTree, WorkspaceTreeEntryKind, WorkspaceTreeNode,
    },
    workspace_tree_render::{TreeRenderParams, render_tree_node},
};

/// Assemble, mtime-rank, cap, and render a [`WorkspaceTree`] from raw discovered entries.
pub(crate) fn assemble_workspace_tree(
    raw: RawTreeInput,
    config: &ValidatedTreeConfig,
) -> WorkspaceTree {
    let mut by_path: BTreeMap<String, RawTreeEntry> = BTreeMap::new();
    let mut depth_limited_dirs = raw.depth_limited_dirs;
    let mut hit_max_depth = raw.walk_hit_max_depth;
    let mut root_depth_limited = raw.walk_hit_max_depth && config.max_depth == 0;

    for entry in raw.entries {
        let trimmed = entry.rel_path.trim_matches('/');
        if trimmed.is_empty() {
            continue;
        }
        let depth = trimmed.split('/').count();
        if depth > config.max_depth {
            hit_max_depth = true;
            if config.max_depth == 0 {
                root_depth_limited = true;
            } else if let Some(ancestor) = nth_ancestor(trimmed, config.max_depth) {
                depth_limited_dirs.insert(ancestor.to_owned());
            }
            continue;
        }
        let key = trimmed.to_owned();
        by_path
            .entry(key.clone())
            .and_modify(|existing| {
                if existing.modified_unix_ms.is_none() && entry.modified_unix_ms.is_some() {
                    existing.modified_unix_ms = entry.modified_unix_ms;
                }
                if existing.byte_size == 0 && entry.byte_size > 0 {
                    existing.byte_size = entry.byte_size;
                }
            })
            .or_insert(RawTreeEntry {
                rel_path: key,
                kind: entry.kind,
                byte_size: entry.byte_size,
                modified_unix_ms: entry.modified_unix_ms,
            });
    }

    // Synthesize any missing parent directory nodes (e.g. from brokers that omit parent entries).
    let existing_paths: Vec<String> = by_path.keys().cloned().collect();
    for path in existing_paths {
        let mut cursor = path.as_str();
        while let Some((parent, _)) = cursor.rsplit_once('/') {
            if !by_path.contains_key(parent) {
                by_path.insert(
                    parent.to_owned(),
                    RawTreeEntry {
                        rel_path: parent.to_owned(),
                        kind: WorkspaceTreeEntryKind::Directory,
                        byte_size: 0,
                        modified_unix_ms: None,
                    },
                );
            }
            cursor = parent;
        }
    }

    let discovered_entries = by_path.len();

    let mut by_parent: BTreeMap<String, Vec<WorkspaceTreeNode>> = BTreeMap::new();
    for entry in by_path.into_values() {
        let (parent_path, name) = match entry.rel_path.rsplit_once('/') {
            Some((parent, leaf)) => (parent.to_owned(), leaf.to_owned()),
            None => (String::new(), entry.rel_path.clone()),
        };
        let depth = entry.rel_path.split('/').count();
        let depth_limited = entry.kind == WorkspaceTreeEntryKind::Directory
            && (depth_limited_dirs.contains(&entry.rel_path)
                || (raw.walk_hit_max_depth
                    && depth_limited_dirs.is_empty()
                    && depth == config.max_depth));

        let node = WorkspaceTreeNode {
            name,
            relative_path: entry.rel_path,
            kind: entry.kind,
            byte_size: entry.byte_size,
            modified_unix_ms: entry.modified_unix_ms,
            depth,
            children: Vec::new(),
            omitted_children: 0,
            depth_limited,
            has_preserved_oldest: false,
        };
        by_parent.entry(parent_path).or_default().push(node);
    }

    let mut root = WorkspaceTreeNode {
        name: raw.root_label.clone(),
        relative_path: String::new(),
        kind: WorkspaceTreeEntryKind::Directory,
        byte_size: 0,
        modified_unix_ms: None,
        depth: 0,
        children: Vec::new(),
        omitted_children: 0,
        depth_limited: root_depth_limited,
        has_preserved_oldest: false,
    };
    attach_children(&mut root, &mut by_parent);

    if config.sort_order == TreeSortOrder::MtimeDescPropagated {
        propagate_directory_mtimes(&mut root);
    }
    let ranked_by_mtime = config.sort_order != TreeSortOrder::Lexical && any_node_has_mtime(&root);

    sort_tree_children(&mut root, config.sort_order);

    let mut hit_per_dir_limit = false;
    if let Some(per_dir) = config.per_dir_limit {
        apply_per_dir_limit(&mut root, per_dir, &mut hit_per_dir_limit);
    }

    let mut hit_max_entries = raw.walk_hit_max_entries;
    if count_non_root_nodes(&root) > config.max_entries {
        hit_max_entries = true;
        apply_global_max_entries(&mut root, config.max_entries, config.sort_order);
    }

    let total_entries = count_non_root_nodes(&root);

    let mut truncation_reasons = Vec::new();
    if hit_max_depth {
        truncation_reasons.push(TreeTruncationReason::MaxDepth);
    }
    if hit_max_entries {
        truncation_reasons.push(TreeTruncationReason::MaxEntries);
    }
    if hit_per_dir_limit {
        truncation_reasons.push(TreeTruncationReason::PerDirLimit);
    }
    if raw.broker_truncated {
        truncation_reasons.push(TreeTruncationReason::BrokerTruncated);
    }

    let render_output = render_tree_node(
        &root,
        &TreeRenderParams {
            style: config.render_style,
            metadata: config.metadata_mode,
            max_lines: config.max_lines,
            max_output_bytes: config.max_output_bytes,
            max_depth: config.max_depth,
            max_entries: config.max_entries,
            base_truncation_reasons: &truncation_reasons,
        },
    );

    if render_output.hit_max_lines {
        truncation_reasons.push(TreeTruncationReason::MaxLines);
    }
    if render_output.hit_max_output_bytes {
        truncation_reasons.push(TreeTruncationReason::MaxOutputBytes);
    }

    let truncated = !truncation_reasons.is_empty();

    WorkspaceTree {
        root_label: raw.root_label,
        max_depth: config.max_depth,
        render_style: config.render_style,
        root,
        rendered: render_output.rendered,
        total_entries,
        discovered_entries,
        total_lines: render_output.total_lines,
        rendered_bytes: render_output.rendered_bytes,
        truncated,
        truncation_reasons,
        ranked_by_mtime,
    }
}

fn nth_ancestor(rel_path: &str, depth: usize) -> Option<&str> {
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
    (seen.saturating_add(1) == depth).then_some(rel_path)
}

fn attach_children(
    node: &mut WorkspaceTreeNode,
    by_parent: &mut BTreeMap<String, Vec<WorkspaceTreeNode>>,
) {
    if let Some(mut children) = by_parent.remove(&node.relative_path) {
        for child in &mut children {
            if child.kind == WorkspaceTreeEntryKind::Directory {
                attach_children(child, by_parent);
            }
        }
        node.children = children;
    }
}

fn propagate_directory_mtimes(node: &mut WorkspaceTreeNode) -> Option<u64> {
    let mut max_child_mtime: Option<u64> = None;
    for child in &mut node.children {
        let child_mtime = if child.kind == WorkspaceTreeEntryKind::Directory {
            propagate_directory_mtimes(child)
        } else {
            child.modified_unix_ms
        };
        if let Some(ts) = child_mtime {
            max_child_mtime = Some(max_child_mtime.map_or(ts, |prev| prev.max(ts)));
        }
    }
    if node.depth > 0 && node.kind == WorkspaceTreeEntryKind::Directory {
        node.modified_unix_ms = match (node.modified_unix_ms, max_child_mtime) {
            (Some(own), Some(child)) => Some(own.max(child)),
            (Some(own), None) => Some(own),
            (None, Some(child)) => Some(child),
            (None, None) => None,
        };
    }
    node.modified_unix_ms
}

fn any_node_has_mtime(node: &WorkspaceTreeNode) -> bool {
    if node.depth > 0 && node.modified_unix_ms.is_some() {
        return true;
    }
    node.children.iter().any(any_node_has_mtime)
}

fn compare_nodes(
    left: &WorkspaceTreeNode,
    right: &WorkspaceTreeNode,
    sort_order: TreeSortOrder,
) -> Ordering {
    match sort_order {
        TreeSortOrder::Lexical => left.name.cmp(&right.name),
        TreeSortOrder::MtimeDescPropagated | TreeSortOrder::MtimeDescOwn => {
            match (left.modified_unix_ms, right.modified_unix_ms) {
                (Some(left_ts), Some(right_ts)) => right_ts
                    .cmp(&left_ts)
                    .then_with(|| left.name.cmp(&right.name)),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => left.name.cmp(&right.name),
            }
        }
    }
}

fn sort_tree_children(node: &mut WorkspaceTreeNode, sort_order: TreeSortOrder) {
    node.children
        .sort_by(|left, right| compare_nodes(left, right, sort_order));
    for child in &mut node.children {
        if !child.children.is_empty() {
            sort_tree_children(child, sort_order);
        }
    }
}

fn apply_per_dir_limit(node: &mut WorkspaceTreeNode, limit: usize, hit_limit: &mut bool) {
    if node.children.len() > limit {
        let dropped = node.children.len().saturating_sub(limit);
        let mut kept = Vec::with_capacity(limit);
        if limit == 1 {
            if let Some(newest) = node.children.first().cloned() {
                kept.push(newest);
            }
            node.has_preserved_oldest = false;
        } else {
            let recent_len = limit.saturating_sub(1);
            for item in node.children.iter().take(recent_len).cloned() {
                kept.push(item);
            }
            if let Some(oldest) = node.children.last().cloned() {
                kept.push(oldest);
            }
            node.has_preserved_oldest = true;
        }
        node.children = kept;
        node.omitted_children = node.omitted_children.saturating_add(dropped);
        *hit_limit = true;
    }

    for child in &mut node.children {
        if child.kind == WorkspaceTreeEntryKind::Directory {
            apply_per_dir_limit(child, limit, hit_limit);
        }
    }
}

fn count_non_root_nodes(node: &WorkspaceTreeNode) -> usize {
    let mut total: usize = 0;
    for child in &node.children {
        total = total
            .saturating_add(1)
            .saturating_add(count_non_root_nodes(child));
    }
    total
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct PriorityItem {
    has_mtime: bool,
    mtime_ms: u64,
    depth_rev: Reverse<usize>,
    path_rev: Reverse<String>,
}

impl Ord for PriorityItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.has_mtime
            .cmp(&other.has_mtime)
            .then_with(|| self.mtime_ms.cmp(&other.mtime_ms))
            .then_with(|| self.depth_rev.cmp(&other.depth_rev))
            .then_with(|| self.path_rev.cmp(&other.path_rev))
    }
}

impl PartialOrd for PriorityItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Apply the global `max_entries` bound by preserving top-level (depth-1) overview entries first,
/// then expanding deeper nodes in global best-first priority order so recently edited nested
/// files surface even under tight entry budgets.
fn apply_global_max_entries(
    root: &mut WorkspaceTreeNode,
    max_entries: usize,
    sort_order: TreeSortOrder,
) {
    let mut selected: BTreeSet<String> = BTreeSet::new();
    let mut node_index: BTreeMap<String, Vec<PriorityItem>> = BTreeMap::new();
    index_children_for_priority(root, sort_order, &mut node_index);

    // Phase 1: Preserve depth-1 overview entries up to `max_entries`.
    let mut frontier: BinaryHeap<PriorityItem> = BinaryHeap::new();
    for child in root.children.iter().take(max_entries) {
        selected.insert(child.relative_path.clone());
        if let Some(grandchildren) = node_index.get(&child.relative_path) {
            for item in grandchildren {
                frontier.push(item.clone());
            }
        }
    }

    // Phase 2: Fill remaining budget across deeper subtrees in priority order.
    while selected.len() < max_entries {
        let Some(top) = frontier.pop() else {
            break;
        };
        let rel_path = top.path_rev.0;
        if selected.insert(rel_path.clone()) {
            if let Some(next_children) = node_index.get(&rel_path) {
                for item in next_children {
                    frontier.push(item.clone());
                }
            }
        }
    }

    prune_unselected_nodes(root, &selected);
}

fn index_children_for_priority(
    node: &WorkspaceTreeNode,
    sort_order: TreeSortOrder,
    out: &mut BTreeMap<String, Vec<PriorityItem>>,
) {
    if node.children.is_empty() {
        return;
    }
    let items: Vec<PriorityItem> = node
        .children
        .iter()
        .map(|child| {
            let (has_mtime, mtime_ms) = match sort_order {
                TreeSortOrder::Lexical => (false, 0),
                TreeSortOrder::MtimeDescPropagated | TreeSortOrder::MtimeDescOwn => (
                    child.modified_unix_ms.is_some(),
                    child.modified_unix_ms.unwrap_or(0),
                ),
            };
            PriorityItem {
                has_mtime,
                mtime_ms,
                depth_rev: Reverse(child.depth),
                path_rev: Reverse(child.relative_path.clone()),
            }
        })
        .collect();
    out.insert(node.relative_path.clone(), items);
    for child in &node.children {
        if !child.children.is_empty() {
            index_children_for_priority(child, sort_order, out);
        }
    }
}

fn prune_unselected_nodes(node: &mut WorkspaceTreeNode, selected: &BTreeSet<String>) {
    let oldest_path = if node.has_preserved_oldest {
        node.children
            .last()
            .map(|child| child.relative_path.clone())
    } else {
        None
    };

    let original_len = node.children.len();
    let mut kept = Vec::with_capacity(original_len);
    for mut child in std::mem::take(&mut node.children) {
        if selected.contains(&child.relative_path) {
            prune_unselected_nodes(&mut child, selected);
            kept.push(child);
        }
    }

    let dropped_here = original_len.saturating_sub(kept.len());
    if dropped_here > 0 {
        node.omitted_children = node.omitted_children.saturating_add(dropped_here);
    }
    if let Some(ref oldest) = oldest_path {
        let oldest_still_last = kept
            .last()
            .is_some_and(|child| child.relative_path == *oldest);
        if !oldest_still_last {
            node.has_preserved_oldest = false;
        }
    }
    node.children = kept;
}
