//! Hashline formatting, prefix stripping, and truncation-marker detection shared across
//! `read_file` and `grep`.

use std::fmt::Write as _;

use crate::read_selector::LineRange;

pub(super) fn normalize_lf_no_bom(raw: &str) -> String {
    let stripped = raw.strip_prefix('\u{FEFF}').unwrap_or(raw);
    if !stripped.contains('\r') {
        return stripped.to_owned();
    }
    let mut out = String::with_capacity(stripped.len());
    let mut chars = stripped.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                let _ = chars.next();
            }
            out.push('\n');
        } else {
            out.push(ch);
        }
    }
    out
}

/// Compute the uppercase 4-hex XXH32 hashline content tag matching `oms-tool-edit::file_hash`.
pub fn compute_hashline_tag(lf_text: &str) -> String {
    const PRIME1: u32 = 0x9E37_79B1;
    const PRIME2: u32 = 0x85EB_CA77;
    const PRIME3: u32 = 0xC2B2_AE3D;
    const PRIME4: u32 = 0x27D4_EB2F;
    const PRIME5: u32 = 0x1656_67B1;

    struct Xxh32 {
        total_len: u64,
        acc1: u32,
        acc2: u32,
        acc3: u32,
        acc4: u32,
        mem: [u8; 16],
        mem_size: usize,
    }

    impl Xxh32 {
        const fn new() -> Self {
            Self {
                total_len: 0,
                acc1: PRIME1.wrapping_add(PRIME2),
                acc2: PRIME2,
                acc3: 0,
                acc4: 0_u32.wrapping_sub(PRIME1),
                mem: [0; 16],
                mem_size: 0,
            }
        }

        const fn round(acc: u32, lane: u32) -> u32 {
            acc.wrapping_add(lane.wrapping_mul(PRIME2))
                .rotate_left(13)
                .wrapping_mul(PRIME1)
        }

        const fn stripe(&mut self, block: &[u8; 16]) {
            self.acc1 = Self::round(
                self.acc1,
                u32::from_le_bytes([block[0], block[1], block[2], block[3]]),
            );
            self.acc2 = Self::round(
                self.acc2,
                u32::from_le_bytes([block[4], block[5], block[6], block[7]]),
            );
            self.acc3 = Self::round(
                self.acc3,
                u32::from_le_bytes([block[8], block[9], block[10], block[11]]),
            );
            self.acc4 = Self::round(
                self.acc4,
                u32::from_le_bytes([block[12], block[13], block[14], block[15]]),
            );
        }

        fn update(&mut self, mut data: &[u8]) {
            if data.is_empty() {
                return;
            }
            self.total_len = self.total_len.wrapping_add(data.len() as u64);
            if self.mem_size > 0 {
                let need = 16 - self.mem_size;
                if data.len() < need {
                    if let Some(dst) = self.mem.get_mut(self.mem_size..self.mem_size + data.len()) {
                        dst.copy_from_slice(data);
                    }
                    self.mem_size += data.len();
                    return;
                }
                if let (Some(dst), Some(head)) =
                    (self.mem.get_mut(self.mem_size..16), data.get(..need))
                {
                    dst.copy_from_slice(head);
                }
                let block = self.mem;
                self.stripe(&block);
                self.mem_size = 0;
                data = data.get(need..).unwrap_or(&[]);
            }
            while let Some((chunk, rest)) = data.split_first_chunk::<16>() {
                self.stripe(chunk);
                data = rest;
            }
            if !data.is_empty() {
                if let Some(dst) = self.mem.get_mut(..data.len()) {
                    dst.copy_from_slice(data);
                }
                self.mem_size = data.len();
            }
        }

        fn digest(&self) -> u32 {
            let mut hash = if self.total_len >= 16 {
                self.acc1
                    .rotate_left(1)
                    .wrapping_add(self.acc2.rotate_left(7))
                    .wrapping_add(self.acc3.rotate_left(12))
                    .wrapping_add(self.acc4.rotate_left(18))
            } else {
                PRIME5
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "XXH32 specification explicitly adds total_len mod 2^32"
            )]
            {
                hash = hash.wrapping_add(self.total_len as u32);
            }
            let mut tail = self.mem.get(..self.mem_size).unwrap_or(&[]);
            while let Some((lane_bytes, rest)) = tail.split_first_chunk::<4>() {
                let lane = u32::from_le_bytes(*lane_bytes);
                hash = hash
                    .wrapping_add(lane.wrapping_mul(PRIME3))
                    .rotate_left(17)
                    .wrapping_mul(PRIME4);
                tail = rest;
            }
            for &byte in tail {
                hash = hash
                    .wrapping_add(u32::from(byte).wrapping_mul(PRIME5))
                    .rotate_left(11)
                    .wrapping_mul(PRIME1);
            }
            hash ^= hash >> 15;
            hash = hash.wrapping_mul(PRIME2);
            hash ^= hash >> 13;
            hash = hash.wrapping_mul(PRIME3);
            hash ^= hash >> 16;
            hash
        }
    }

    let bytes = lf_text.as_bytes();
    let mut hasher = Xxh32::new();
    let mut run_start = 0_usize;
    let mut line_start = 0_usize;
    for segment in lf_text.split_inclusive('\n') {
        let line = segment.strip_suffix('\n').unwrap_or(segment);
        let kept = line.trim_end_matches([' ', '\t', '\r']).len();
        if kept < line.len() {
            if let Some(slice) = bytes.get(run_start..line_start + kept) {
                hasher.update(slice);
            }
            run_start = line_start + line.len();
        }
        line_start += segment.len();
    }
    if let Some(rest) = bytes.get(run_start..) {
        hasher.update(rest);
    }
    format!("{:04X}", hasher.digest() & 0xffff)
}

/// Compute the 4-hex lowercase XXH32 per-line anchor tag used in `N:xxxx|...` hashline rows.
pub fn compute_line_hash_tag(line: &str) -> String {
    compute_hashline_tag(line).to_ascii_lowercase()
}

/// Format a single 1-based line in `N:xxxx|...` hashline format.
pub fn format_hashline_line(line_number: u64, line: &str) -> String {
    let hash_tag = compute_line_hash_tag(line);
    format!("{line_number}:{hash_tag}|{line}")
}

/// Format the `[PATH#TAG]` file header, quoting paths that contain whitespace or delimiter characters.
pub(super) fn format_hashline_header(path: &str, tag: &str) -> String {
    if path
        .chars()
        .any(|ch| ch.is_whitespace() || ch == '#' || ch == ']' || ch == '"')
    {
        let escaped = path.replace('\\', "\\\\").replace('"', "\\\"");
        format!("[\"{escaped}\"#{tag}]")
    } else {
        format!("[{path}#{tag}]")
    }
}

/// Numbered lines of a file under its `[PATH#TAG]` header.
pub(super) struct HashlineWindow {
    pub(super) text: String,
    /// The lines that `text` shows, `None` for all lines of the file.
    pub(super) displayed: Option<Vec<u32>>,
    /// Whether requested lines are missing because of the byte limit.
    pub(super) is_cut: bool,
}

/// Show up to `limit_lines` lines from `offset_line` on, in at most `max_bytes`. The numbers and
/// line breaks count too, because a file can have millions of empty lines.
///
/// Only the header line and at most 256 bytes of notes about missing lines come on top, so that even
/// the smallest limit says how to go on. Lines are never cut.
pub(super) fn format_hashline_window(
    path: &str,
    tag: &str,
    lf_text: &str,
    offset_line: Option<u32>,
    limit_lines: Option<u32>,
    max_bytes: usize,
) -> HashlineWindow {
    let header = format_hashline_header(path, tag);

    if lf_text.is_empty() {
        return HashlineWindow {
            text: header,
            displayed: Some(Vec::new()),
            is_cut: false,
        };
    }

    let total = lf_text.lines().count();
    let start_idx = offset_line.unwrap_or(1).saturating_sub(1) as usize;
    let end_idx = match limit_lines {
        Some(limit) => start_idx.saturating_add(limit as usize).min(total),
        None => total,
    };

    let mut out = header;
    let mut shown = Vec::new();
    let mut left = max_bytes;
    let mut is_cut = false;
    if start_idx > 0 && start_idx < total {
        out.push_str("\n…");
    }
    for (idx, line) in lf_text
        .lines()
        .enumerate()
        .skip(start_idx)
        .take(end_idx.saturating_sub(start_idx))
    {
        let line_no = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
        let row_start = out.len();
        #[expect(
            clippy::let_underscore_must_use,
            reason = "writing into a String is infallible"
        )]
        let _ = write!(out, "\n{line_no}:{line}");
        let row_len = out.len().saturating_sub(row_start);
        let Some(rest) = left.checked_sub(row_len) else {
            out.truncate(row_start);
            push_cut_notice(&mut out, line_no, row_len, shown.is_empty());
            is_cut = true;
            break;
        };
        left = rest;
        shown.push(line_no);
    }
    if end_idx < total && !is_cut {
        out.push_str("\n…");
    }
    HashlineWindow {
        text: out,
        displayed: (shown.len() < total).then_some(shown),
        is_cut,
    }
}

/// Format one or more sorted, merged 1-based [`LineRange`] selections in hashline format within
/// `max_bytes`.
pub(super) fn format_hashline_ranges(
    path: &str,
    tag: &str,
    lf_text: &str,
    ranges: &[LineRange],
    max_bytes: usize,
) -> HashlineWindow {
    let header = format_hashline_header(path, tag);
    if lf_text.is_empty() || ranges.is_empty() {
        return HashlineWindow {
            text: header,
            displayed: Some(Vec::new()),
            is_cut: false,
        };
    }

    let lines: Vec<&str> = lf_text.lines().collect();
    let total = lines.len();
    let mut out = header;
    let mut shown = Vec::new();
    let mut left = max_bytes;
    let mut is_cut = false;
    let mut last_emitted: Option<usize> = None;

    'outer: for range in ranges {
        let start_idx = range.start_line.saturating_sub(1) as usize;
        if start_idx >= total {
            continue;
        }
        let end_idx = match range.end_line {
            Some(end) => (end as usize).min(total),
            None => total,
        };
        if start_idx >= end_idx {
            continue;
        }

        let need_gap = match last_emitted {
            None => start_idx > 0,
            Some(prev) => start_idx > prev.saturating_add(1),
        };
        if need_gap {
            out.push_str("\n…");
        }

        for idx in start_idx..end_idx {
            let Some(&line) = lines.get(idx) else {
                break;
            };
            let line_no = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
            let row_start = out.len();
            #[expect(
                clippy::let_underscore_must_use,
                reason = "writing into a String is infallible"
            )]
            let _ = write!(out, "\n{line_no}:{line}");
            let row_len = out.len().saturating_sub(row_start);
            let Some(rest) = left.checked_sub(row_len) else {
                out.truncate(row_start);
                push_cut_notice(&mut out, line_no, row_len, shown.is_empty());
                is_cut = true;
                break 'outer;
            };
            left = rest;
            shown.push(line_no);
            last_emitted = Some(idx);
        }
    }

    if !is_cut && last_emitted.is_some_and(|last| last.saturating_add(1) < total) {
        out.push_str("\n…");
    }

    HashlineWindow {
        text: out,
        displayed: (shown.len() < total).then_some(shown),
        is_cut,
    }
}

/// Format one or more sorted, merged 1-based [`LineRange`] selections as raw text within
/// `max_bytes`. Returns `(text, displayed_lines, truncated)`.
pub(super) fn format_raw_ranges(
    lf_text: &str,
    ranges: &[LineRange],
    max_bytes: usize,
) -> (String, Vec<u32>, bool) {
    if lf_text.is_empty() || ranges.is_empty() {
        return (String::new(), Vec::new(), false);
    }

    let lines: Vec<&str> = lf_text.lines().collect();
    let total = lines.len();
    let mut out = String::new();
    let mut shown = Vec::new();
    let mut left = max_bytes;
    let mut truncated = false;

    'outer: for range in ranges {
        let start_idx = range.start_line.saturating_sub(1) as usize;
        if start_idx >= total {
            continue;
        }
        let end_idx = match range.end_line {
            Some(end) => (end as usize).min(total),
            None => total,
        };
        for idx in start_idx..end_idx {
            let Some(&line) = lines.get(idx) else {
                break;
            };
            let row_start = out.len();
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(line);
            let row_len = out.len().saturating_sub(row_start);
            let Some(rest) = left.checked_sub(row_len) else {
                out.truncate(row_start);
                truncated = true;
                break 'outer;
            };
            left = rest;
            shown.push(u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX));
        }
    }

    (out, shown, truncated)
}

/// Say that the lines from `line_no` on are missing, and how to get them. `row_len` is the size of
/// that line with its number and line break.
fn push_cut_notice(out: &mut String, line_no: u32, row_len: usize, is_first: bool) {
    let next_line = line_no.saturating_add(1);
    #[expect(
        clippy::let_underscore_must_use,
        reason = "writing into a String is infallible"
    )]
    let _ = if is_first {
        write!(
            out,
            "\n… (line {line_no} needs {row_len} bytes with its number, more than `max_bytes` allows; read it with `hashline: false` and a byte `offset`, or skip it with `offset_line: {next_line}`)"
        )
    } else {
        write!(
            out,
            "\n… (output limit reached; continue with `offset_line: {line_no}`)"
        )
    };
}

/// Result of inspecting and optionally stripping accidental hashline display prefixes from
/// `write_file` content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StripHashlineResult {
    /// Cleaned text with copied hashline prefixes removed (or unchanged original text).
    pub text: String,
    /// `true` if any hashline prefixes or `[path#TAG]` headers were stripped.
    pub stripped: bool,
}

/// Strip accidental hashline prefixes (`N:xxxx|...`, or `[path#TAG]` + sequential `N:...` /
/// `N|...` lines) when a model pastes read/grep output into `write_file`.
///
/// Conservative on plain numbered content without hash tags or a `[path#TAG]` header so
/// legitimate YAML/config/CSV lines such as `8080: http` are never modified.
pub fn strip_hashline_prefixes(content: &str) -> StripHashlineResult {
    if content.is_empty() {
        return StripHashlineResult {
            text: String::new(),
            stripped: false,
        };
    }

    let had_crlf = content.contains("\r\n");
    let had_trailing_newline = content.ends_with('\n');
    let lf = normalize_lf_no_bom(content);
    let mut raw_lines: Vec<&str> = lf.split('\n').collect();
    if had_trailing_newline && raw_lines.last() == Some(&"") {
        let _ = raw_lines.pop();
    }

    if raw_lines.is_empty() {
        return StripHashlineResult {
            text: content.to_owned(),
            stripped: false,
        };
    }

    // Strategy 1: Every non-empty non-header line carries an explicit `N:xxxx|...` hashline prefix.
    let mut non_empty_content = 0_usize;
    let mut hashed_pipe_count = 0_usize;
    let mut header_count = 0_usize;

    for &line in &raw_lines {
        if line.is_empty() {
            continue;
        }
        if is_hashline_file_header(line) {
            header_count = header_count.saturating_add(1);
            continue;
        }
        non_empty_content = non_empty_content.saturating_add(1);
        if split_hashed_pipe_prefix(line).is_some() {
            hashed_pipe_count = hashed_pipe_count.saturating_add(1);
        }
    }

    if non_empty_content > 0 && hashed_pipe_count == non_empty_content {
        let cleaned: Vec<&str> = raw_lines
            .iter()
            .filter(|&&line| !is_hashline_file_header(line))
            .map(|&line| {
                if line.is_empty() {
                    ""
                } else {
                    strip_repeated_hashed_pipe(line)
                }
            })
            .collect();
        return rebuild_stripped_text(&cleaned, had_crlf, had_trailing_newline);
    }

    // Strategy 2: Payload begins with a `[path#TAG]` header AND every non-empty content row has
    // sequential `N:` or `N|` prefixes (as emitted by `read_file` hashline mode).
    if header_count > 0 && non_empty_content > 0 && all_rows_sequential_numbered(&raw_lines) {
        let cleaned: Vec<&str> = raw_lines
            .iter()
            .filter(|&&line| !is_hashline_file_header(line))
            .map(|&line| {
                if line.is_empty() {
                    ""
                } else {
                    split_numbered_row(line).map_or(line, |(_, body)| body)
                }
            })
            .collect();
        return rebuild_stripped_text(&cleaned, had_crlf, had_trailing_newline);
    }

    StripHashlineResult {
        text: content.to_owned(),
        stripped: false,
    }
}

fn rebuild_stripped_text(
    lines: &[&str],
    had_crlf: bool,
    had_trailing_newline: bool,
) -> StripHashlineResult {
    let sep = if had_crlf { "\r\n" } else { "\n" };
    let mut out = lines.join(sep);
    if had_trailing_newline {
        out.push_str(sep);
    }
    StripHashlineResult {
        text: out,
        stripped: true,
    }
}

fn is_hashline_file_header(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(inner) = trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
    else {
        return false;
    };
    let Some((path, tag)) = inner.rsplit_once('#') else {
        return false;
    };
    !path.is_empty() && tag.len() == 4 && tag.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Split an explicit `N:xxxx|body` prefix emitted by OMS tools (with optional leading whitespace
/// or grep sigil `>>` / `*` / `+` / `-`).
///
/// Requires an exact 4-hex-digit tag matching [`compute_line_hash_tag`] of `body` so ordinary
/// user lines such as `09:00|Standup` are never mistaken for hashline anchors.
fn split_hashed_pipe_prefix(line: &str) -> Option<(u64, &str)> {
    let rest = strip_optional_grep_sigil(line);
    let digit_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digit_len == 0 {
        return None;
    }
    let number: u64 = rest.get(..digit_len)?.parse().ok()?;
    let after_num = rest.get(digit_len..)?.strip_prefix(':')?;
    let hex_len = after_num.bytes().take_while(u8::is_ascii_hexdigit).count();
    if hex_len != 4 {
        return None;
    }
    let tag = after_num.get(..4)?;
    let body = after_num.get(4..)?.strip_prefix('|')?;
    if !tag.eq_ignore_ascii_case(&compute_line_hash_tag(body)) {
        return None;
    }
    Some((number, body))
}

fn strip_repeated_hashed_pipe(mut line: &str) -> &str {
    while let Some((_, body)) = split_hashed_pipe_prefix(line) {
        line = body;
    }
    line
}

fn strip_optional_grep_sigil(line: &str) -> &str {
    let trimmed = line.trim_start();
    let after_arrows = trimmed
        .strip_prefix(">>>")
        .or_else(|| trimmed.strip_prefix(">>"))
        .map_or(trimmed, str::trim_start);
    after_arrows
        .strip_prefix(['*', '+', '-'])
        .map_or(after_arrows, str::trim_start)
}

fn split_numbered_row(line: &str) -> Option<(u64, &str)> {
    if let Some(hashed) = split_hashed_pipe_prefix(line) {
        return Some(hashed);
    }
    let rest = strip_optional_grep_sigil(line);
    let digit_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digit_len == 0 {
        return None;
    }
    let number: u64 = rest.get(..digit_len)?.parse().ok()?;
    let body = rest.get(digit_len..)?.strip_prefix([':', '|'])?;
    Some((number, body))
}

fn all_rows_sequential_numbered(lines: &[&str]) -> bool {
    let mut previous: Option<u64> = None;
    for &line in lines {
        if line.is_empty() || is_hashline_file_header(line) {
            previous = None;
            continue;
        }
        let Some((number, _)) = split_numbered_row(line) else {
            return false;
        };
        if previous.is_some_and(|prev| prev.checked_add(1) != Some(number)) {
            return false;
        }
        previous = Some(number);
    }
    true
}

/// Returns `true` when `line` is an OMS `read_file` truncation or column-cap notice indicating
/// an incomplete read projection.
pub fn is_read_truncation_notice(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }

    // Native `oms-tool-files` `format_hashline_window` cut notices.
    if let Some(rest) = trimmed
        .strip_prefix("… (")
        .or_else(|| trimmed.strip_prefix("... ("))
    {
        if rest.starts_with("output limit reached") {
            return true;
        }
        if rest.starts_with("line ") && rest.contains(" more than `max_bytes` allows") {
            return true;
        }
    }

    // Bracketed OMS read truncation / elision / column-cap notices.
    let Some(body) = trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
    else {
        return false;
    };

    let showing_notice = body.starts_with("Showing ")
        && (body.contains(" line") || body.contains("lines ") || body.contains("bytes "))
        && (body.contains(" of ") || body.contains(" elided") || body.contains("truncated"));
    let more_notice = (body.starts_with("More lines in ")
        || body
            .split_once(" more line")
            .is_some_and(|(count, _)| count.parse::<usize>().is_ok()))
        && body.contains(" in ")
        && body.contains(". Use ")
        && body.ends_with(" to continue");
    let elided_notice = (body.starts_with('…') || body.starts_with("..."))
        && body.contains("ln elided;")
        && body.contains("re-read needed ranges");
    let oversized_line_notice =
        body.starts_with("Line ") && body.contains(" exceeds ") && body.contains(" limit.");
    let column_cap_notice = (body.contains("truncated to ") && body.contains(" column"))
        || (body.contains("Lines truncated at column"));

    showing_notice || more_notice || elided_notice || oversized_line_notice || column_cap_notice
}

/// Inspect raw write content for an OMS incomplete read-projection truncation marker.
///
/// Checks both explicit OMS truncation/column-cap notices anywhere in `content`, and partial
/// hashline projections (`[path#TAG]` or `N:xxxx|` rows paired with standalone `…` or
/// `N-M: …` elision lines). Returns the offending notice line when detected.
pub fn find_read_truncation_marker(content: &str) -> Option<&str> {
    let mut has_hashline_projection = false;
    let mut elision_line: Option<&str> = None;

    for line in content.lines() {
        let trimmed = line.trim();
        if is_read_truncation_notice(trimmed) {
            return Some(trimmed);
        }
        if is_hashline_file_header(trimmed) || split_hashed_pipe_prefix(trimmed).is_some() {
            has_hashline_projection = true;
        } else if elision_line.is_none() && (trimmed == "…" || is_range_elision_line(trimmed)) {
            elision_line = Some(trimmed);
        }
    }

    if has_hashline_projection {
        elision_line
    } else {
        None
    }
}

fn is_range_elision_line(trimmed: &str) -> bool {
    let Some((range_part, body)) = trimmed.split_once(':') else {
        return false;
    };
    let Some((start, end)) = range_part.split_once('-') else {
        return false;
    };
    let start_ok = !start.is_empty()
        && !start.starts_with('0')
        && start.bytes().all(|byte| byte.is_ascii_digit());
    let end_ok =
        !end.is_empty() && !end.starts_with('0') && end.bytes().all(|byte| byte.is_ascii_digit());
    start_ok && end_ok && matches!(body.trim(), "…" | "...")
}
