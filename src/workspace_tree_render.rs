//! Compact, Unicode, and ASCII workspace tree rendering and startup prompt formatting.
//!
//! Renders deterministic UTC `YYYY-MM-DD HH:MM` timestamps derived strictly from file
//! modification times (never wall-clock relative ages) so embedded startup `<workspace-tree>`
//! blocks remain byte-identical across repeated sessions and preserve provider KV-cache prefixes.

use std::collections::BTreeSet;

use crate::workspace_tree::{
    TreeMetadataMode, TreeRenderStyle, TreeTruncationReason, WorkspaceTree, WorkspaceTreeEntryKind,
    WorkspaceTreeNode,
};

/// Alignment cap on label column width in [`TreeMetadataMode::Aligned`] to prevent one very long
/// filename from amplifying whitespace padding across every line (`CS-37`).
const MAX_ALIGNED_LABEL_WIDTH: usize = 64;

/// Maximum UTF-8 bytes permitted for a single sanitized display name (`CS-37`).
const MAX_DISPLAY_NAME_BYTES: usize = 256;

/// Internal rendered line representation prior to column alignment and byte capping.
#[derive(Debug, Clone)]
struct RenderedLine {
    label: String,
    depth: usize,
    is_root: bool,
    size: Option<String>,
    timestamp: Option<String>,
}

/// Output of rendering a [`WorkspaceTreeNode`] tree with line and byte bounds.
pub(crate) struct TreeRenderOutput {
    pub(crate) rendered: String,
    pub(crate) total_lines: usize,
    pub(crate) rendered_bytes: usize,
    pub(crate) hit_max_lines: bool,
    pub(crate) hit_max_output_bytes: bool,
}

/// Parameters controlling how [`render_tree_node`] formats and bounds a tree.
pub(crate) struct TreeRenderParams<'params> {
    pub(crate) style: TreeRenderStyle,
    pub(crate) metadata: TreeMetadataMode,
    pub(crate) max_lines: Option<usize>,
    pub(crate) max_output_bytes: usize,
    pub(crate) max_depth: usize,
    pub(crate) max_entries: usize,
    pub(crate) base_truncation_reasons: &'params [TreeTruncationReason],
}

/// Render a [`WorkspaceTreeNode`] hierarchy into bounded text honoring `style`, `metadata`,
/// `max_lines`, and `max_output_bytes` (`CS-37`).
pub(crate) fn render_tree_node(
    root: &WorkspaceTreeNode,
    params: &TreeRenderParams<'_>,
) -> TreeRenderOutput {
    let mut raw_lines = Vec::new();
    let mut ancestors_have_more = Vec::new();
    collect_node_lines(
        root,
        params.style,
        params.metadata,
        &mut ancestors_have_more,
        true,
        &mut raw_lines,
    );

    let extra_notes = build_footer_notes(
        params.base_truncation_reasons,
        params.max_depth,
        params.max_entries,
    );
    let (capped_lines, hit_max_lines) =
        apply_line_cap(raw_lines, params.max_lines, &extra_notes, params.style);

    let formatted_lines = format_rendered_lines(&capped_lines, params.metadata);
    let (rendered, hit_max_output_bytes) = apply_max_output_bytes(
        &formatted_lines,
        params.max_lines,
        params.max_output_bytes,
        params.style,
    );
    let rendered_bytes = rendered.len();
    let total_lines = if rendered.is_empty() {
        0
    } else {
        rendered.lines().count()
    };

    TreeRenderOutput {
        rendered,
        total_lines,
        rendered_bytes,
        hit_max_lines,
        hit_max_output_bytes,
    }
}

/// Render a [`WorkspaceTree`] into a compact `<workspace-tree>` system-prompt block suitable for
/// startup system-prompt context.
///
/// Returns an empty string when `tree.rendered` is empty. When `tree.truncated` is `true`, appends
/// a concise instruction pointing the model at `tree`, `glob`, and `read_file` to inspect deeper.
/// Output uses deterministic UTC timestamps (never wall-clock ages) so repeated startup prompt
/// renders remain byte-identical when files have not changed.
pub fn render_startup_workspace_tree(tree: &WorkspaceTree) -> String {
    let trimmed = tree.rendered.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let is_ascii = tree.render_style == TreeRenderStyle::Ascii;
    let depth_bound = if is_ascii { "<=" } else { "≤" };
    let dash = if is_ascii { "--" } else { "—" };
    let order_label = if tree.ranked_by_mtime {
        "newest mtime first"
    } else {
        "lexical order"
    };

    let mut lines = vec![
        "<workspace-tree>".to_owned(),
        format!(
            "Working-directory layout (root: {}): {order_label}; depth {depth_bound} {}.",
            sanitize_display_name(&tree.root_label),
            tree.max_depth
        ),
        trimmed.to_owned(),
    ];
    if tree.truncated {
        lines.push(format!(
            "Some entries were elided to bound the tree {dash} use `tree`, `glob`, or `read_file` to inspect deeper."
        ));
    }
    lines.push("</workspace-tree>".to_owned());
    lines.join("\n")
}

/// Sanitize an untrusted filesystem name into a single-line, control-character-free display string
/// bounded to [`MAX_DISPLAY_NAME_BYTES`] (`CS-37`).
fn sanitize_display_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_DISPLAY_NAME_BYTES));
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\u{001B}' {
            // Strip ANSI CSI sequences (`ESC [ ... <final>`).
            if chars.peek() == Some(&'[') {
                let _ = chars.next();
                for seq_ch in chars.by_ref() {
                    if ('@'..='~').contains(&seq_ch) {
                        break;
                    }
                }
            }
            continue;
        }
        let replacement = if ch.is_control() { ' ' } else { ch };
        if out.len().saturating_add(replacement.len_utf8()) > MAX_DISPLAY_NAME_BYTES {
            break;
        }
        out.push(replacement);
    }
    out
}

/// Format a byte length into a concise human-readable token (`0B`, `512B`, `1.2KB`, `14KB`,
/// `2.5MB`, `1.0GB`) using pure checked integer arithmetic (`CS-36`).
pub fn format_byte_size(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    if bytes < KIB {
        return format!("{bytes}B");
    }

    let (unit_div, suffix) = if bytes < MIB {
        (KIB, "KB")
    } else if bytes < GIB {
        (MIB, "MB")
    } else {
        (GIB, "GB")
    };

    let whole = bytes.checked_div(unit_div).unwrap_or(0);
    if whole < 10 {
        let remainder = bytes.checked_rem(unit_div).unwrap_or(0);
        let tenths = remainder
            .saturating_mul(10)
            .checked_div(unit_div)
            .unwrap_or(0);
        format!("{whole}.{tenths}{suffix}")
    } else {
        format!("{whole}{suffix}")
    }
}

/// Deterministic UTC `YYYY-MM-DD HH:MM` timestamp derived from Unix milliseconds using Howard
/// Hinnant's civil-from-days algorithm in pure checked integer arithmetic (`CS-36`).
pub fn format_unix_ms_utc(unix_ms: u64) -> String {
    const MS_PER_SEC: u64 = 1_000;
    const SECS_PER_DAY: u64 = 86_400;
    const SECS_PER_HOUR: u64 = 3_600;
    const SECS_PER_MIN: u64 = 60;

    let unix_secs = unix_ms.checked_div(MS_PER_SEC).unwrap_or(0);
    let days_since_epoch = unix_secs.checked_div(SECS_PER_DAY).unwrap_or(0);
    let secs_of_day = unix_secs.checked_rem(SECS_PER_DAY).unwrap_or(0);
    let hour = secs_of_day.checked_div(SECS_PER_HOUR).unwrap_or(0);
    let minute = secs_of_day
        .checked_rem(SECS_PER_HOUR)
        .unwrap_or(0)
        .checked_div(SECS_PER_MIN)
        .unwrap_or(0);

    let (year, month, day) = civil_from_days(days_since_epoch);
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}")
}

fn civil_from_days(days_since_unix_epoch: u64) -> (i64, u32, u32) {
    let z_days = i64::try_from(days_since_unix_epoch)
        .unwrap_or(0)
        .saturating_add(719_468);
    let era = z_days.div_euclid(146_097);
    let day_of_era = z_days.rem_euclid(146_097);
    let year_of_era = day_of_era
        .saturating_sub(day_of_era.div_euclid(1_460))
        .saturating_add(day_of_era.div_euclid(36_524))
        .saturating_sub(day_of_era.div_euclid(146_096))
        .div_euclid(365);
    let raw_year = year_of_era.saturating_add(era.saturating_mul(400));
    let day_of_year = day_of_era.saturating_sub(
        year_of_era
            .saturating_mul(365)
            .saturating_add(year_of_era.div_euclid(4))
            .saturating_sub(year_of_era.div_euclid(100)),
    );
    let month_prime = day_of_year
        .saturating_mul(5)
        .saturating_add(2)
        .div_euclid(153);
    let day = day_of_year
        .saturating_sub(
            month_prime
                .saturating_mul(153)
                .saturating_add(2)
                .div_euclid(5),
        )
        .saturating_add(1);
    let month = if month_prime < 10 {
        month_prime.saturating_add(3)
    } else {
        month_prime.saturating_sub(9)
    };
    let year = if month <= 2 {
        raw_year.saturating_add(1)
    } else {
        raw_year
    };

    (
        year,
        u32::try_from(month).unwrap_or(1),
        u32::try_from(day).unwrap_or(1),
    )
}

fn entry_display_suffix(kind: WorkspaceTreeEntryKind) -> &'static str {
    match kind {
        WorkspaceTreeEntryKind::Directory => "/",
        WorkspaceTreeEntryKind::Symlink => "@",
        WorkspaceTreeEntryKind::File | WorkspaceTreeEntryKind::Other => "",
    }
}

fn entry_size_column(node: &WorkspaceTreeNode) -> Option<String> {
    match node.kind {
        WorkspaceTreeEntryKind::File => Some(format_byte_size(node.byte_size)),
        WorkspaceTreeEntryKind::Directory => None,
        WorkspaceTreeEntryKind::Symlink => Some("symlink".to_owned()),
        WorkspaceTreeEntryKind::Other => Some("special".to_owned()),
    }
}

fn format_prefix(
    style: TreeRenderStyle,
    depth: usize,
    ancestors_have_more: &[bool],
    is_last: bool,
) -> String {
    match style {
        TreeRenderStyle::Compact => format!("{}- ", "  ".repeat(depth)),
        TreeRenderStyle::Unicode => {
            let mut prefix = String::with_capacity(ancestors_have_more.len().saturating_mul(4) + 6);
            for &has_more in ancestors_have_more {
                prefix.push_str(if has_more { "│   " } else { "    " });
            }
            prefix.push_str(if is_last { "└── " } else { "├── " });
            prefix
        }
        TreeRenderStyle::Ascii => {
            let mut prefix = String::with_capacity(ancestors_have_more.len().saturating_mul(4) + 4);
            for &has_more in ancestors_have_more {
                prefix.push_str(if has_more { "|   " } else { "    " });
            }
            prefix.push_str(if is_last { "`-- " } else { "|-- " });
            prefix
        }
    }
}

fn omitted_marker_text(style: TreeRenderStyle, count: usize) -> String {
    match style {
        TreeRenderStyle::Ascii => format!("... {count} more"),
        TreeRenderStyle::Compact | TreeRenderStyle::Unicode => format!("… {count} more"),
    }
}

fn collect_node_lines(
    node: &WorkspaceTreeNode,
    style: TreeRenderStyle,
    metadata: TreeMetadataMode,
    ancestors_have_more: &mut Vec<bool>,
    is_last: bool,
    out: &mut Vec<RenderedLine>,
) {
    let display_name = sanitize_display_name(&node.name);
    if node.depth == 0 {
        out.push(RenderedLine {
            label: display_name,
            depth: 0,
            is_root: true,
            size: None,
            timestamp: None,
        });
    } else {
        let prefix = format_prefix(style, node.depth, ancestors_have_more, is_last);
        let suffix = entry_display_suffix(node.kind);
        let (size, timestamp) = if metadata == TreeMetadataMode::None {
            (None, None)
        } else {
            (
                entry_size_column(node),
                node.modified_unix_ms.map(format_unix_ms_utc),
            )
        };
        out.push(RenderedLine {
            label: format!("{prefix}{display_name}{suffix}"),
            depth: node.depth,
            is_root: false,
            size,
            timestamp,
        });
    }

    let child_depth = node.depth.saturating_add(1);
    let has_omitted = node.omitted_children > 0;
    let show_middle_marker = has_omitted && node.has_preserved_oldest && node.children.len() >= 2;
    let show_tail_marker = has_omitted && !show_middle_marker;

    if node.depth > 0 {
        ancestors_have_more.push(!is_last);
    }

    if show_middle_marker {
        let recent_len = node.children.len().saturating_sub(1);
        for child in node.children.iter().take(recent_len) {
            collect_node_lines(child, style, metadata, ancestors_have_more, false, out);
        }
        let marker_prefix = format_prefix(style, child_depth, ancestors_have_more, false);
        out.push(RenderedLine {
            label: format!(
                "{marker_prefix}{}",
                omitted_marker_text(style, node.omitted_children)
            ),
            depth: child_depth,
            is_root: false,
            size: None,
            timestamp: None,
        });
        if let Some(oldest) = node.children.last() {
            collect_node_lines(oldest, style, metadata, ancestors_have_more, true, out);
        }
    } else {
        let child_count = node.children.len();
        for (idx, child) in node.children.iter().enumerate() {
            let child_is_last = !show_tail_marker && idx.saturating_add(1) == child_count;
            collect_node_lines(
                child,
                style,
                metadata,
                ancestors_have_more,
                child_is_last,
                out,
            );
        }
        if show_tail_marker {
            let marker_prefix = format_prefix(style, child_depth, ancestors_have_more, true);
            out.push(RenderedLine {
                label: format!(
                    "{marker_prefix}{}",
                    omitted_marker_text(style, node.omitted_children)
                ),
                depth: child_depth,
                is_root: false,
                size: None,
                timestamp: None,
            });
        }
    }

    if node.depth > 0 {
        let _ = ancestors_have_more.pop();
    }
}

fn build_footer_notes(
    reasons: &[TreeTruncationReason],
    max_depth: usize,
    max_entries: usize,
) -> Vec<String> {
    let mut notes = Vec::new();
    for reason in reasons {
        match reason {
            TreeTruncationReason::MaxDepth => notes.push(format!("max_depth={max_depth}")),
            TreeTruncationReason::MaxEntries => notes.push(format!("max_entries={max_entries}")),
            TreeTruncationReason::BrokerTruncated => notes.push("broker_truncated".to_owned()),
            TreeTruncationReason::PerDirLimit
            | TreeTruncationReason::MaxLines
            | TreeTruncationReason::MaxOutputBytes => {}
        }
    }
    notes
}

fn format_footer_line(
    style: TreeRenderStyle,
    elided_lines: usize,
    extra_notes: &[String],
) -> String {
    let ellipsis = match style {
        TreeRenderStyle::Ascii => "...",
        TreeRenderStyle::Compact | TreeRenderStyle::Unicode => "…",
    };

    let mut parts = Vec::new();
    if elided_lines > 0 {
        parts.push(format!("{elided_lines}ln elided"));
    }
    if !extra_notes.is_empty() {
        parts.push(format!("truncated: {}", extra_notes.join(", ")));
    }
    format!("[{ellipsis}{}{ellipsis}]", parts.join("; "))
}

fn apply_line_cap(
    lines: Vec<RenderedLine>,
    max_lines: Option<usize>,
    extra_notes: &[String],
    style: TreeRenderStyle,
) -> (Vec<RenderedLine>, bool) {
    let needs_extra_footer = !extra_notes.is_empty();
    let Some(limit) = max_lines else {
        let mut kept = lines;
        if needs_extra_footer {
            kept.push(RenderedLine {
                label: format_footer_line(style, 0, extra_notes),
                depth: 0,
                is_root: false,
                size: None,
                timestamp: None,
            });
        }
        return (kept, false);
    };

    let total_with_footer = lines.len().saturating_add(usize::from(needs_extra_footer));
    if total_with_footer <= limit {
        let mut kept = lines;
        if needs_extra_footer {
            kept.push(RenderedLine {
                label: format_footer_line(style, 0, extra_notes),
                depth: 0,
                is_root: false,
                size: None,
                timestamp: None,
            });
        }
        return (kept, false);
    }

    if limit <= 1 {
        let kept = lines.into_iter().take(limit).collect();
        return (kept, true);
    }

    let target = limit.saturating_sub(1);
    let to_drop = lines.len().saturating_sub(target);

    // Elide deepest trailing lines first (depth > 1), falling back to trailing depth-1 lines
    // only when depth-1 alone exceeds `target`, so root and top-level structure survive whenever
    // the line budget allows.
    let mut removable: Vec<(usize, usize)> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| !line.is_root)
        .map(|(idx, line)| (line.depth, idx))
        .collect();
    removable.sort_by(|left, right| right.0.cmp(&left.0).then_with(|| right.1.cmp(&left.1)));

    let drop_count = to_drop.min(removable.len());
    let dropped_indices: BTreeSet<usize> = removable
        .into_iter()
        .take(drop_count)
        .map(|(_, idx)| idx)
        .collect();

    let mut kept: Vec<RenderedLine> = lines
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| !dropped_indices.contains(idx))
        .map(|(_, line)| line)
        .collect();

    kept.push(RenderedLine {
        label: format_footer_line(style, drop_count, extra_notes),
        depth: 0,
        is_root: false,
        size: None,
        timestamp: None,
    });

    (kept, drop_count > 0)
}

fn format_rendered_lines(lines: &[RenderedLine], metadata: TreeMetadataMode) -> Vec<String> {
    match metadata {
        TreeMetadataMode::None => lines.iter().map(|line| line.label.clone()).collect(),
        TreeMetadataMode::Compact => lines
            .iter()
            .map(|line| {
                if line.size.is_none() && line.timestamp.is_none() {
                    return line.label.clone();
                }
                let mut row = line.label.clone();
                if let Some(ref size) = line.size {
                    row.push(' ');
                    row.push_str(size);
                }
                if let Some(ref timestamp) = line.timestamp {
                    row.push(' ');
                    row.push_str(timestamp);
                }
                row
            })
            .collect(),
        TreeMetadataMode::Aligned => {
            let max_label_len = lines
                .iter()
                .filter(|line| line.size.is_some() || line.timestamp.is_some())
                .map(|line| line.label.chars().count())
                .max()
                .unwrap_or(0)
                .min(MAX_ALIGNED_LABEL_WIDTH);
            let target_col = max_label_len.saturating_add(2);

            lines
                .iter()
                .map(|line| {
                    if line.size.is_none() && line.timestamp.is_none() {
                        return line.label.clone();
                    }
                    let label_len = line.label.chars().count();
                    let pad = target_col.saturating_sub(label_len).max(2);
                    let size_text = line.size.as_deref().unwrap_or("");
                    match line.timestamp.as_deref() {
                        Some(timestamp) => format!(
                            "{}{}{size_text:<8}  {timestamp}",
                            line.label,
                            " ".repeat(pad)
                        )
                        .trim_end()
                        .to_owned(),
                        None => format!("{}{}{size_text}", line.label, " ".repeat(pad))
                            .trim_end()
                            .to_owned(),
                    }
                })
                .collect()
        }
    }
}

fn apply_max_output_bytes(
    lines: &[String],
    max_lines: Option<usize>,
    max_output_bytes: usize,
    style: TreeRenderStyle,
) -> (String, bool) {
    let full = lines.join("\n");
    if full.len() <= max_output_bytes {
        return (full, false);
    }

    let full_marker = match style {
        TreeRenderStyle::Ascii => "[...truncated: max_output_bytes...]",
        TreeRenderStyle::Compact | TreeRenderStyle::Unicode => "[…truncated: max_output_bytes…]",
    };
    let short_marker = match style {
        TreeRenderStyle::Ascii => "...",
        TreeRenderStyle::Compact | TreeRenderStyle::Unicode => "…",
    };

    let allow_multiple_lines = max_lines != Some(1);

    if full_marker.len() <= max_output_bytes {
        if let Some(budget_for_lines) =
            max_output_bytes.checked_sub(full_marker.len().saturating_add(1))
        {
            if allow_multiple_lines {
                let mut kept = String::with_capacity(max_output_bytes);
                let mut kept_any = false;

                for line in lines {
                    let needed = if kept_any {
                        line.len().saturating_add(1)
                    } else {
                        line.len()
                    };
                    if kept.len().saturating_add(needed) > budget_for_lines {
                        break;
                    }
                    if kept_any {
                        kept.push('\n');
                    }
                    kept.push_str(line);
                    kept_any = true;
                }

                if kept_any {
                    kept.push('\n');
                    kept.push_str(full_marker);
                    return (kept, true);
                }

                if budget_for_lines > 0 {
                    if let Some(first_line) = lines.first() {
                        let prefix = truncate_utf8_prefix(first_line, budget_for_lines);
                        if !prefix.is_empty() {
                            return (format!("{prefix}\n{full_marker}"), true);
                        }
                    }
                }
            } else if budget_for_lines > 0 {
                if let Some(first_line) = lines.first() {
                    let prefix = truncate_utf8_prefix(first_line, budget_for_lines);
                    if !prefix.is_empty() {
                        return (format!("{prefix} {full_marker}"), true);
                    }
                }
            }
        }
        return (full_marker.to_owned(), true);
    }

    let fallback_source = if allow_multiple_lines {
        full.as_str()
    } else {
        lines.first().map_or("", String::as_str)
    };

    if short_marker.len() <= max_output_bytes {
        let prefix_budget = max_output_bytes.saturating_sub(short_marker.len());
        let prefix = truncate_utf8_prefix(fallback_source, prefix_budget);
        return (format!("{prefix}{short_marker}"), true);
    }

    (
        truncate_utf8_prefix(fallback_source, max_output_bytes).to_owned(),
        true,
    )
}

fn truncate_utf8_prefix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    text.get(..end).unwrap_or("")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_max_output_bytes_respects_exact_marker_budget_with_empty_first_line() {
        for style in [
            TreeRenderStyle::Ascii,
            TreeRenderStyle::Compact,
            TreeRenderStyle::Unicode,
        ] {
            let full_marker_len = match style {
                TreeRenderStyle::Ascii => "[...truncated: max_output_bytes...]".len(),
                TreeRenderStyle::Compact | TreeRenderStyle::Unicode => {
                    "[…truncated: max_output_bytes…]".len()
                }
            };
            let lines = vec![String::new(), "a".repeat(200)];

            let (exact, truncated_exact) =
                apply_max_output_bytes(&lines, None, full_marker_len, style);
            assert!(truncated_exact);
            assert!(
                exact.len() <= full_marker_len,
                "style {style:?} exceeded exact marker budget {full_marker_len}: {} bytes ({exact:?})",
                exact.len()
            );

            let (plus_one, truncated_plus_one) =
                apply_max_output_bytes(&lines, None, full_marker_len + 1, style);
            assert!(truncated_plus_one);
            assert!(
                plus_one.len() <= full_marker_len + 1,
                "style {style:?} exceeded marker+1 budget: {} bytes",
                plus_one.len()
            );
        }
    }

    #[test]
    fn apply_max_output_bytes_respects_single_line_cap_when_line_exceeds_byte_budget() {
        let unicode_line = "日本語_".repeat(30);
        let ascii_line = "x".repeat(120);

        for style in [TreeRenderStyle::Ascii, TreeRenderStyle::Compact] {
            let full_marker_len = match style {
                TreeRenderStyle::Ascii => "[...truncated: max_output_bytes...]".len(),
                TreeRenderStyle::Compact | TreeRenderStyle::Unicode => {
                    "[…truncated: max_output_bytes…]".len()
                }
            };
            for line in [&ascii_line, &unicode_line] {
                let lines = vec![line.clone()];
                for budget in [
                    full_marker_len + 12,
                    full_marker_len + 2,
                    full_marker_len + 1,
                    full_marker_len,
                    10,
                    2,
                    1,
                ] {
                    let (rendered, truncated) =
                        apply_max_output_bytes(&lines, Some(1), budget, style);
                    assert!(truncated);
                    assert!(
                        rendered.len() <= budget,
                        "budget {budget} exceeded: {} bytes ({rendered:?})",
                        rendered.len()
                    );
                    assert!(
                        rendered.lines().count() <= 1,
                        "max_lines=Some(1) violated for budget {budget}: {rendered:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn render_startup_workspace_tree_reflects_lexical_order_when_unranked_by_mtime() {
        let base_root = WorkspaceTreeNode {
            name: ".".to_owned(),
            relative_path: String::new(),
            kind: WorkspaceTreeEntryKind::Directory,
            byte_size: 0,
            modified_unix_ms: None,
            depth: 0,
            children: Vec::new(),
            omitted_children: 0,
            depth_limited: false,
            has_preserved_oldest: false,
        };
        let lexical_compact = WorkspaceTree {
            root_label: ".".to_owned(),
            max_depth: 3,
            render_style: TreeRenderStyle::Compact,
            root: base_root.clone(),
            rendered: ".\n  - a.rs".to_owned(),
            total_entries: 1,
            discovered_entries: 1,
            total_lines: 2,
            rendered_bytes: 10,
            truncated: false,
            truncation_reasons: Vec::new(),
            ranked_by_mtime: false,
        };
        let prompt = render_startup_workspace_tree(&lexical_compact);
        assert!(prompt.contains("lexical order; depth ≤ 3."));
        assert!(!prompt.contains("newest mtime first"));

        let lexical_ascii = WorkspaceTree {
            render_style: TreeRenderStyle::Ascii,
            ..lexical_compact
        };
        let ascii_prompt = render_startup_workspace_tree(&lexical_ascii);
        assert!(ascii_prompt.is_ascii());
        assert!(ascii_prompt.contains("lexical order; depth <= 3."));
        assert!(!ascii_prompt.contains("newest mtime first"));
    }
}
