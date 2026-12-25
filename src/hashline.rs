//! Hashline formatting shared across `read_file` and `grep`.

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

/// Stands for lines that were not asked for.
const GAP_MARKER: &str = "\n…";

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
    let start_line = offset_line.unwrap_or(1).max(1);
    let end_line = limit_lines.map(|limit| start_line.saturating_add(limit.saturating_sub(1)));
    let range = LineRange {
        start_line,
        end_line,
    };
    format_hashline_ranges(path, tag, lf_text, &[range], max_bytes)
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
            out.push_str(GAP_MARKER);
        }

        // There can be one gap per range, so only the first is a note that comes on top.
        if need_gap && last_emitted.is_some() {
            left = left.saturating_sub(GAP_MARKER.len());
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
        out.push_str(GAP_MARKER);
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
            if !shown.is_empty() {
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
