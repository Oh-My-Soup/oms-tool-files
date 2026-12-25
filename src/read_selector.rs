//! Inline path selectors (`:10-50`, `:-20`, `:10-20,40-50`, `:conflicts`, `:raw`)
//! and git merge conflict scanning for `read_file` and `grep`.

use std::fmt::Write as _;

use oms_sdk::SdkError;

use crate::hashline::format_hashline_header;

/// Inclusive 1-based line range (`end_line: None` means open-ended to EOF).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineRange {
    /// 1-based inclusive start line (`>= 1`).
    pub start_line: u32,
    /// Optional 1-based inclusive end line (`>= start_line`). `None` reads to EOF.
    pub end_line: Option<u32>,
}

impl LineRange {
    /// Returns `true` if `line_number` (1-based) falls inside this inclusive range.
    pub const fn contains(self, line_number: u32) -> bool {
        if line_number < self.start_line {
            return false;
        }
        match self.end_line {
            Some(end) => line_number <= end,
            None => true,
        }
    }
}

/// Parsed representation of an inline read selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedReadSelector {
    /// No inline selector was present (read whole file / default view).
    WholeFile,
    /// `:raw`: return verbatim raw text without hashline or notebook formatting.
    Raw,
    /// `:conflicts`: scan and display unresolved git merge conflict blocks.
    Conflicts,
    /// Explicit sorted, merged 1-based line ranges, optionally combined with `:raw`.
    Lines { ranges: Vec<LineRange>, raw: bool },
    /// `:-N` tail selector (last `count` lines), optionally combined with explicit ranges and/or `:raw`.
    Tail {
        count: u32,
        ranges: Vec<LineRange>,
        raw: bool,
    },
}

/// Resolved selector after pinning any `:-N` tail against the file's total line count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedReadSelector {
    /// No inline selector (whole file / default view).
    WholeFile,
    /// Verbatim raw output.
    Raw,
    /// Git merge conflict scan.
    Conflicts,
    /// Concrete sorted, merged 1-based line ranges.
    Lines { ranges: Vec<LineRange>, raw: bool },
}

impl ParsedReadSelector {
    /// Returns `true` when `:raw` was requested (alone or compounded with ranges/tail).
    pub const fn is_raw(&self) -> bool {
        matches!(
            self,
            Self::Raw | Self::Lines { raw: true, .. } | Self::Tail { raw: true, .. }
        )
    }

    /// Resolve any `:-N` tail selector against `total_lines`.
    pub fn resolve_tail(self, total_lines: u32) -> ResolvedReadSelector {
        match self {
            Self::WholeFile => ResolvedReadSelector::WholeFile,
            Self::Raw => ResolvedReadSelector::Raw,
            Self::Conflicts => ResolvedReadSelector::Conflicts,
            Self::Lines { ranges, raw } => ResolvedReadSelector::Lines { ranges, raw },
            Self::Tail {
                count,
                mut ranges,
                raw,
            } => {
                if total_lines > 0 {
                    let start_line = total_lines.saturating_sub(count).saturating_add(1).max(1);
                    ranges.push(LineRange {
                        start_line,
                        end_line: Some(total_lines.max(start_line)),
                    });
                }
                let merged = merge_line_ranges(ranges);
                ResolvedReadSelector::Lines {
                    ranges: merged,
                    raw,
                }
            }
        }
    }
}

/// Split a filesystem path from a trailing inline selector (`path.rs:10-50`, `path.rs:-20`,
/// `path.rs:10-20,40-50`, `path.rs:conflicts`, `path.rs:raw`, `path.rs:raw:10-50`,
/// `path.rs:10-50:raw`).
///
/// Returns `(base_path, Some(selector_str))` when a selector-shaped suffix is peeled, or
/// `(raw_path, None)` when no selector suffix is present.
pub fn split_path_and_selector(raw_path: &str) -> (&str, Option<&str>) {
    split_selector_from(raw_path, 1)
}

/// Split an internal URI (`scheme://target:selector`) from a trailing inline selector without
/// ever crossing into the `scheme://` prefix.
pub(crate) fn split_uri_and_selector(
    raw_uri: &str,
    min_colon_index: usize,
) -> (&str, Option<&str>) {
    split_selector_from(raw_uri, min_colon_index)
}

fn split_selector_from(raw: &str, min_colon_index: usize) -> (&str, Option<&str>) {
    let Some(colon_idx) = raw.rfind(':') else {
        return (raw, None);
    };
    if colon_idx < min_colon_index {
        return (raw, None);
    }
    let candidate = raw.get(colon_idx.saturating_add(1)..).unwrap_or("");
    if !looks_like_selector_chunk(candidate) {
        return (raw, None);
    }
    let base = raw.get(..colon_idx).unwrap_or("");
    if base.is_empty() {
        return (raw, None);
    }

    // Check for compound two-chunk selector (`path:10-50:raw`, `path:raw:10-50`,
    // `path:conflicts:1-5`, etc.) so both valid and malformed compounds are peeled as a unit
    // and validated fail-closed by `parse_selector`.
    if let Some(prev_colon) = base.rfind(':') {
        if prev_colon >= min_colon_index {
            let prev_chunk = base.get(prev_colon.saturating_add(1)..).unwrap_or("");
            let prev_base = base.get(..prev_colon).unwrap_or("");
            if !prev_base.is_empty() && looks_like_selector_chunk(prev_chunk) {
                let combined = raw.get(prev_colon.saturating_add(1)..).unwrap_or("");
                return (prev_base, Some(combined));
            }
        }
    }

    (base, Some(candidate))
}

fn looks_like_selector_chunk(chunk: &str) -> bool {
    if chunk.is_empty() {
        return false;
    }
    if chunk.eq_ignore_ascii_case("raw") || chunk.eq_ignore_ascii_case("conflicts") {
        return true;
    }
    chunk.split(',').all(looks_like_range_or_tail_part)
}

fn looks_like_range_or_tail_part(part: &str) -> bool {
    if part.is_empty() {
        return false;
    }
    if let Some(rest) = part.strip_prefix('-') {
        // `-20` or malformed `-20-30` / `-0` (peeled so `parse_selector` reports clear error).
        return !rest.is_empty()
            && rest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || byte == b'-' || byte == b'+');
    }
    let stripped = part
        .strip_prefix('L')
        .or_else(|| part.strip_prefix('l'))
        .unwrap_or(part);
    let Some(first_byte) = stripped.bytes().next() else {
        return false;
    };
    if !first_byte.is_ascii_digit() {
        return false;
    }
    // Accept `N`, `N-M`, `N-`, `N+K`, `N..M`, `N..` (including optional `L` before rhs).
    let after_digits = stripped.trim_start_matches(|ch: char| ch.is_ascii_digit());
    if after_digits.is_empty() {
        return true;
    }
    let rhs = if let Some(tail) = after_digits.strip_prefix("..") {
        tail
    } else if let Some(tail) = after_digits.strip_prefix('-') {
        tail
    } else if let Some(tail) = after_digits.strip_prefix('+') {
        if tail.is_empty() {
            return false;
        }
        tail
    } else {
        return false;
    };
    let rhs_clean = rhs
        .strip_prefix('L')
        .or_else(|| rhs.strip_prefix('l'))
        .unwrap_or(rhs);
    rhs_clean.bytes().all(|byte| byte.is_ascii_digit())
}

/// Parse an optional selector string (without leading `:`) into a [`ParsedReadSelector`].
pub fn parse_selector(selector: Option<&str>) -> Result<ParsedReadSelector, SdkError> {
    let Some(raw_sel) = selector else {
        return Ok(ParsedReadSelector::WholeFile);
    };
    if raw_sel.is_empty() {
        return Err(SdkError::InvalidArgument(
            "empty inline selector `:` is invalid".into(),
        ));
    }
    if !raw_sel.contains(':') {
        if raw_sel.eq_ignore_ascii_case("raw") {
            return Ok(ParsedReadSelector::Raw);
        }
        if raw_sel.eq_ignore_ascii_case("conflicts") {
            return Ok(ParsedReadSelector::Conflicts);
        }
        return parse_range_or_tail_list(raw_sel, false);
    }

    let chunks: Vec<&str> = raw_sel.split(':').collect();
    if chunks.len() == 2 {
        if let (Some(&first), Some(&second)) = (chunks.first(), chunks.get(1)) {
            let range_chunk = if first.eq_ignore_ascii_case("raw") {
                Some(second)
            } else if second.eq_ignore_ascii_case("raw") {
                Some(first)
            } else {
                None
            };
            if let Some(chunk) = range_chunk {
                if !chunk.eq_ignore_ascii_case("raw") && !chunk.eq_ignore_ascii_case("conflicts") {
                    return parse_range_or_tail_list(chunk, true);
                }
            }
        }
    }

    Err(SdkError::InvalidArgument(format!(
        "invalid inline selector `:{raw_sel}`; use `:N`, `:N-M`, `:N+K`, `:N-`, `:-N`, comma-separated ranges, `:raw`, `:conflicts`, or a range combined with `:raw`"
    )))
}

/// Parse a comma-separated line-range list (no `:raw`, no `:conflicts`, no `:-N` tail).
///
/// Used by `grep` to filter matches to explicit line ranges.
pub fn parse_line_ranges(selector: &str) -> Result<Vec<LineRange>, SdkError> {
    if selector.is_empty() {
        return Err(SdkError::InvalidArgument(
            "line-range selector must not be empty".into(),
        ));
    }
    let mut parsed = Vec::new();
    for part in selector.split(',') {
        parsed.push(parse_single_line_range(part)?);
    }
    Ok(merge_line_ranges(parsed))
}

fn parse_range_or_tail_list(chunk: &str, raw: bool) -> Result<ParsedReadSelector, SdkError> {
    let mut tail_count: u32 = 0;
    let mut ranges = Vec::new();

    for part in chunk.split(',') {
        if part.is_empty() {
            return Err(SdkError::InvalidArgument(format!(
                "invalid empty range entry in selector `:{chunk}`"
            )));
        }
        if let Some(tail_digits) = part.strip_prefix('-') {
            if tail_digits.is_empty() || !tail_digits.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err(SdkError::InvalidArgument(format!(
                    "invalid tail selector `{part}`; use `:-N` with N >= 1"
                )));
            }
            let count: u32 = tail_digits.parse().map_err(|_| {
                SdkError::InvalidArgument(format!("tail line count `{part}` out of range"))
            })?;
            if count == 0 {
                return Err(SdkError::InvalidArgument(
                    "tail selector `:-0` is invalid; count must be >= 1".into(),
                ));
            }
            tail_count = tail_count.max(count);
        } else {
            ranges.push(parse_single_line_range(part)?);
        }
    }

    if tail_count > 0 {
        let merged = if ranges.is_empty() {
            Vec::new()
        } else {
            merge_line_ranges(ranges)
        };
        Ok(ParsedReadSelector::Tail {
            count: tail_count,
            ranges: merged,
            raw,
        })
    } else if !ranges.is_empty() {
        Ok(ParsedReadSelector::Lines {
            ranges: merge_line_ranges(ranges),
            raw,
        })
    } else {
        Err(SdkError::InvalidArgument(format!(
            "invalid inline selector `:{chunk}`"
        )))
    }
}

fn parse_single_line_range(part: &str) -> Result<LineRange, SdkError> {
    let trimmed = part
        .strip_prefix('L')
        .or_else(|| part.strip_prefix('l'))
        .unwrap_or(part);
    let digit_len = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if digit_len == 0 {
        return Err(SdkError::InvalidArgument(format!(
            "invalid line range `{part}`"
        )));
    }
    let start_str = trimmed.get(..digit_len).unwrap_or("");
    let rest = trimmed.get(digit_len..).unwrap_or("");
    let start_line: u32 = start_str.parse().map_err(|_| {
        SdkError::InvalidArgument(format!("line number `{start_str}` out of range"))
    })?;
    if start_line == 0 {
        return Err(SdkError::InvalidArgument(
            "line selector 0 is invalid; lines are 1-indexed (use `:1`)".into(),
        ));
    }

    if rest.is_empty() {
        return Ok(LineRange {
            start_line,
            end_line: Some(start_line),
        });
    }

    if let Some(count_str) = rest.strip_prefix('+') {
        let count_clean = count_str
            .strip_prefix('L')
            .or_else(|| count_str.strip_prefix('l'))
            .unwrap_or(count_str);
        if count_clean.is_empty() || !count_clean.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(SdkError::InvalidArgument(format!(
                "invalid line count range `{part}`"
            )));
        }
        let count: u32 = count_clean.parse().map_err(|_| {
            SdkError::InvalidArgument(format!("line count `{count_clean}` out of range"))
        })?;
        if count == 0 {
            return Err(SdkError::InvalidArgument(format!(
                "invalid range `{part}`: count must be >= 1"
            )));
        }
        let end_line = start_line.saturating_add(count.saturating_sub(1));
        return Ok(LineRange {
            start_line,
            end_line: Some(end_line),
        });
    }

    let end_raw = if let Some(tail) = rest.strip_prefix("..") {
        tail
    } else if let Some(tail) = rest.strip_prefix('-') {
        tail
    } else {
        return Err(SdkError::InvalidArgument(format!(
            "invalid line range `{part}`"
        )));
    };

    if end_raw.is_empty() {
        return Ok(LineRange {
            start_line,
            end_line: None,
        });
    }
    let end_clean = end_raw
        .strip_prefix('L')
        .or_else(|| end_raw.strip_prefix('l'))
        .unwrap_or(end_raw);
    if end_clean.is_empty() || !end_clean.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(SdkError::InvalidArgument(format!(
            "invalid line range `{part}`"
        )));
    }
    let end_line: u32 = end_clean.parse().map_err(|_| {
        SdkError::InvalidArgument(format!("line number `{end_clean}` out of range"))
    })?;
    if end_line < start_line {
        return Err(SdkError::InvalidArgument(format!(
            "invalid range `{part}`: end ({end_line}) must be >= start ({start_line})"
        )));
    }

    Ok(LineRange {
        start_line,
        end_line: Some(end_line),
    })
}

/// Sort `ranges` by `start_line` and merge overlapping or adjacent intervals.
fn merge_line_ranges(mut ranges: Vec<LineRange>) -> Vec<LineRange> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_by_key(|range| range.start_line);
    let mut merged: Vec<LineRange> = Vec::with_capacity(ranges.len());
    for current in ranges {
        if let Some(last) = merged.last_mut() {
            match last.end_line {
                None => {
                    // Open-ended range absorbs all subsequent ranges.
                    break;
                }
                Some(last_end) if current.start_line <= last_end.saturating_add(1) => {
                    last.end_line = current.end_line.map(|cur_end| last_end.max(cur_end));
                    continue;
                }
                Some(_) => {}
            }
        }
        merged.push(current);
    }
    merged
}

/// Returns `true` when `line_number` falls inside any range in `ranges`.
pub(crate) fn is_line_in_ranges(line_number: u32, ranges: &[LineRange]) -> bool {
    ranges.iter().any(|range| range.contains(line_number))
}

/// A completed git merge conflict block detected by `:conflicts`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConflictBlock {
    /// 1-based line number of `<<<<<<<`.
    pub start_line: u32,
    /// Optional 1-based line number of `|||||||` (diff3 base).
    pub base_line: Option<u32>,
    /// 1-based line number of `=======`.
    pub separator_line: u32,
    /// 1-based line number of `>>>>>>>`.
    pub end_line: u32,
    /// Optional label after `<<<<<<< `.
    pub ours_label: Option<String>,
    /// Optional label after `>>>>>>> `.
    pub theirs_label: Option<String>,
}

/// Scan LF-normalized file text for completed git merge conflict blocks.
///
/// Only strict column-0 markers (`<<<<<<<`, `|||||||`, `=======`, `>>>>>>>`) followed by
/// EOL or a space + label are recognized.
pub fn scan_conflict_blocks(lf_text: &str) -> Vec<ConflictBlock> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Phase {
        Idle,
        Ours,
        Base,
        Theirs,
    }

    let mut blocks = Vec::new();
    let mut phase = Phase::Idle;
    let mut start_line: u32 = 0;
    let mut base_line: Option<u32> = None;
    let mut separator_line: u32 = 0;
    let mut ours_label: Option<String> = None;

    for (idx, line) in lf_text.lines().enumerate() {
        let line_no = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);

        if let MarkerMatch::Matched(label) = match_conflict_marker(line, "<<<<<<<") {
            phase = Phase::Ours;
            start_line = line_no;
            base_line = None;
            separator_line = 0;
            ours_label = label;
            continue;
        }

        if phase == Phase::Idle {
            continue;
        }

        if let MarkerMatch::Matched(_) = match_conflict_marker(line, "|||||||") {
            if phase == Phase::Ours {
                phase = Phase::Base;
                base_line = Some(line_no);
            } else {
                phase = Phase::Idle;
            }
            continue;
        }

        if line == "=======" {
            if matches!(phase, Phase::Ours | Phase::Base) {
                phase = Phase::Theirs;
                separator_line = line_no;
            } else {
                phase = Phase::Idle;
            }
            continue;
        }

        if let MarkerMatch::Matched(theirs_label) = match_conflict_marker(line, ">>>>>>>") {
            if phase == Phase::Theirs && separator_line > 0 {
                blocks.push(ConflictBlock {
                    start_line,
                    base_line,
                    separator_line,
                    end_line: line_no,
                    ours_label: ours_label.take(),
                    theirs_label,
                });
            }
            phase = Phase::Idle;
        }
    }

    blocks
}

enum MarkerMatch {
    NoMatch,
    Matched(Option<String>),
}

fn match_conflict_marker(line: &str, prefix: &str) -> MarkerMatch {
    let Some(rest) = line.strip_prefix(prefix) else {
        return MarkerMatch::NoMatch;
    };
    if rest.is_empty() {
        MarkerMatch::Matched(None)
    } else if let Some(label) = rest.strip_prefix(' ') {
        let trimmed = label.trim();
        MarkerMatch::Matched((!trimmed.is_empty()).then(|| trimmed.to_owned()))
    } else {
        MarkerMatch::NoMatch
    }
}

/// Format all detected git merge conflict blocks under `[PATH#TAG]` within `max_bytes`.
///
/// Returns `(formatted_text, displayed_1based_lines, truncated)`.
pub(crate) fn format_conflicts_view(
    path: &str,
    tag: &str,
    lf_text: &str,
    blocks: &[ConflictBlock],
    max_bytes: usize,
) -> (String, Vec<u32>, bool) {
    let header = format_hashline_header(path, tag);
    if blocks.is_empty() {
        return (
            format!("{header}\nNo git merge conflicts found in `{path}`."),
            Vec::new(),
            false,
        );
    }

    let lines: Vec<&str> = lf_text.lines().collect();
    let mut out = format!("{header} ({} conflict(s))", blocks.len());
    let mut displayed = Vec::new();
    let mut left = max_bytes;
    let mut truncated = false;

    'outer: for (block_idx, block) in blocks.iter().enumerate() {
        let banner_start = out.len();
        let conflict_num = block_idx.saturating_add(1);
        #[expect(
            clippy::let_underscore_must_use,
            reason = "writing into a String is infallible"
        )]
        let _ = write!(
            out,
            "\n--- conflict #{conflict_num} (lines {}-{}) ---",
            block.start_line, block.end_line
        );
        let banner_len = out.len().saturating_sub(banner_start);
        if let Some(remaining) = left.checked_sub(banner_len) {
            left = remaining;
        } else {
            out.truncate(banner_start);
            out.push_str("\n… (output limit reached)");
            truncated = true;
            break 'outer;
        }

        for line_no in block.start_line..=block.end_line {
            let line_idx = line_no.saturating_sub(1) as usize;
            let Some(&line_text) = lines.get(line_idx) else {
                continue;
            };
            let row_start = out.len();
            #[expect(
                clippy::let_underscore_must_use,
                reason = "writing into a String is infallible"
            )]
            let _ = write!(out, "\n{line_no}:{line_text}");
            let row_len = out.len().saturating_sub(row_start);
            if let Some(remaining) = left.checked_sub(row_len) {
                left = remaining;
                displayed.push(line_no);
            } else {
                out.truncate(row_start);
                out.push_str("\n… (output limit reached)");
                truncated = true;
                break 'outer;
            }
        }
    }

    (out, displayed, truncated)
}
