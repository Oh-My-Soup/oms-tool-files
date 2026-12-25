//! Broker response processing, regex compilation, and bounded file helpers for [`crate::GrepTool`].

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
};
use oms_sdk::{HostFsGrepResponse, HostFsReadRequest, SdkError, ToolExecutionContext};
use regex::{Regex, RegexBuilder};

use crate::{
    MAX_READ_BYTES_CAP,
    glob_filter::{GlobFilterSet, has_hidden_component, strip_scope_prefix},
    grep::{MAX_GREP_FILE_BYTES, MAX_GREP_LINE_BYTES},
    hashline::{format_hashline_line, normalize_lf_no_bom},
    read_selector::{LineRange, is_line_in_ranges, parse_line_ranges, split_path_and_selector},
};

/// Maximum pattern byte length accepted by `grep` (`CS-37`).
const MAX_GREP_PATTERN_BYTES: usize = 4096;

/// Compiled regex size ceiling (`CS-37`).
const MAX_REGEX_SIZE_BYTES: usize = 2 * 1024 * 1024;

/// Compiled regex DFA size ceiling (`CS-37`).
const MAX_REGEX_DFA_SIZE_BYTES: usize = 2 * 1024 * 1024;

/// Maximum bytes sniffed at file start to skip binary files during on-demand context reads.
const BINARY_SNIFF_BYTES: usize = 8192;

/// Maximum sequential `fs_read` chunks issued per file before treating it as oversized (`CS-37`).
const MAX_BROKER_READ_CHUNKS: usize = 64;

#[derive(Debug, Clone)]
pub(crate) struct RawMatch {
    pub(crate) relative_path: RelativeResourcePath,
    pub(crate) line_number: u32,
    pub(crate) column: Option<u32>,
    pub(crate) line_text: String,
    pub(crate) line_truncated: bool,
}

pub(crate) struct SearchCollection {
    pub(crate) matches: Vec<RawMatch>,
    pub(crate) files_scanned: u64,
    pub(crate) backend_truncated: bool,
    pub(crate) gitignore_hint: Option<String>,
    pub(crate) is_single_file_target: bool,
}

/// Truncate a single grep match/context line to [`MAX_GREP_LINE_BYTES`] on a UTF-8 char boundary.
///
/// Returns `(text, was_truncated)`.
pub(crate) fn truncate_grep_line(line: &str) -> (String, bool) {
    if line.len() <= MAX_GREP_LINE_BYTES {
        return (line.to_owned(), false);
    }
    let mut end = MAX_GREP_LINE_BYTES;
    while end > 0 && !line.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    (line.get(..end).unwrap_or_default().to_owned(), true)
}

pub(crate) fn parse_grep_path_target(
    raw_path: Option<&str>,
) -> Result<(RelativeResourcePath, Option<Vec<LineRange>>), SdkError> {
    let Some(raw) = raw_path else {
        return Ok((RelativeResourcePath::root(), None));
    };
    if raw.is_empty() {
        return Ok((RelativeResourcePath::root(), None));
    }
    let (base, sel_opt) = split_path_and_selector(raw);
    let ranges = match sel_opt {
        None => None,
        Some(sel) => Some(parse_line_ranges(sel).map_err(|_| {
            SdkError::InvalidArgument(format!(
                "invalid grep selector `:{sel}` on `{raw}`; grep supports 1-based line ranges such as `:10-50` or `:10-20,40-50`"
            ))
        })?),
    };
    let rel = RelativeResourcePath::parse(base)?;
    if ranges.is_some() && rel.is_root() {
        return Err(SdkError::InvalidArgument(
            "line-range selector requires a file path".into(),
        ));
    }
    Ok((rel, ranges))
}

pub(crate) fn compile_grep_regex(
    pattern: &str,
    use_regex: bool,
    case_insensitive: bool,
) -> Result<Regex, SdkError> {
    if pattern.is_empty() {
        return Err(SdkError::InvalidArgument(
            "grep pattern must not be empty".into(),
        ));
    }
    if pattern.len() > MAX_GREP_PATTERN_BYTES {
        return Err(SdkError::InvalidArgument(format!(
            "grep pattern length {} exceeds maximum of {MAX_GREP_PATTERN_BYTES} bytes",
            pattern.len()
        )));
    }
    let source = if use_regex {
        pattern.to_owned()
    } else {
        regex::escape(pattern)
    };
    RegexBuilder::new(&source)
        .case_insensitive(case_insensitive)
        .size_limit(MAX_REGEX_SIZE_BYTES)
        .dfa_size_limit(MAX_REGEX_DFA_SIZE_BYTES)
        .build()
        .map_err(|error| {
            SdkError::InvalidArgument(format!("invalid grep regex `{pattern}`: {error}"))
        })
}

async fn probe_broker_gitignore_hint(
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    scope_dir: &RelativeResourcePath,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<Option<String>, SdkError> {
    let gitignore_rel = if scope_dir.is_root() {
        ".gitignore".to_owned()
    } else {
        format!("{}/.gitignore", scope_dir.as_str())
    };
    let Ok(gitignore_path) = RelativeResourcePath::parse(&gitignore_rel) else {
        return Ok(None);
    };
    match ctx
        .host_caps
        .fs_read(HostFsReadRequest {
            root_handle: root_handle.clone(),
            relative_path: gitignore_path,
            offset: 0,
            max_bytes: 4096,
            lease_epoch: epochs.0,
            policy_epoch: epochs.1,
            capability_epoch: epochs.2,
        })
        .await
    {
        Ok(resp) if !resp.content.is_empty() => Ok(Some(
            "Note: `.gitignore` rules are active in brokered search mode (ignored files were skipped); target a specific ignored file directly via `path` if you need to search it."
                .to_owned(),
        )),
        Err(SdkError::StaleEpoch(msg)) => Err(SdkError::StaleEpoch(msg)),
        Ok(_) | Err(_) => Ok(None),
    }
}

pub(crate) async fn fetch_full_utf8_via_broker(
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    relative_path: &RelativeResourcePath,
    max_file_bytes: usize,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<(Option<String>, usize), SdkError> {
    if max_file_bytes == 0 {
        return Ok((None, 0));
    }
    let byte_limit = max_file_bytes.min(MAX_GREP_FILE_BYTES);
    let mut raw_bytes = Vec::new();
    let mut reached_eof = false;

    for _ in 0..MAX_BROKER_READ_CHUNKS {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "grep cancelled during file read".into(),
            ));
        }
        let remaining = byte_limit.saturating_sub(raw_bytes.len());
        let chunk_cap = u32::try_from(remaining.saturating_add(1).min(MAX_READ_BYTES_CAP as usize))
            .unwrap_or(MAX_READ_BYTES_CAP);
        let resp = match ctx
            .host_caps
            .fs_read(HostFsReadRequest {
                root_handle: root_handle.clone(),
                relative_path: relative_path.clone(),
                offset: raw_bytes.len() as u64,
                max_bytes: chunk_cap,
                lease_epoch: epochs.0,
                policy_epoch: epochs.1,
                capability_epoch: epochs.2,
            })
            .await
        {
            Ok(resp) => resp,
            Err(SdkError::NotFound(_)) => return Ok((None, raw_bytes.len())),
            Err(err) => return Err(err),
        };
        let is_empty = resp.content.is_empty();
        raw_bytes.extend_from_slice(&resp.content);
        if usize::try_from(resp.total_size).map_or(true, |total| total > byte_limit)
            || raw_bytes.len() > byte_limit
            || (resp.total_size > 0 && (raw_bytes.len() as u64) > resp.total_size)
        {
            return Ok((None, raw_bytes.len()));
        }
        if resp.eof {
            reached_eof = true;
            break;
        }
        if is_empty {
            return Ok((None, raw_bytes.len()));
        }
    }

    let bytes_read = raw_bytes.len();
    if !reached_eof || looks_binary(&raw_bytes) {
        return Ok((None, bytes_read));
    }
    let Ok(text) = String::from_utf8(raw_bytes) else {
        return Ok((None, bytes_read));
    };
    Ok((Some(normalize_lf_no_bom(&text)), bytes_read))
}

fn looks_binary(bytes: &[u8]) -> bool {
    let probe = bytes
        .get(..bytes.len().min(BINARY_SNIFF_BYTES))
        .unwrap_or(bytes);
    probe.contains(&0)
}

/// Format a grep output row.
///
/// When `line_truncated` is `true`, marks the truncation explicitly and omits any 4-hex hashline
/// tag so `edit` never receives an anchor computed from incomplete line text.
pub(crate) fn format_grep_row(
    use_hashline: bool,
    line_no: u32,
    is_match: bool,
    line_text: &str,
    line_truncated: bool,
) -> String {
    if line_truncated {
        return if use_hashline {
            format!("{line_no}:(truncated)|{line_text}… [truncated]")
        } else if is_match {
            format!("{line_no}:{line_text}… [truncated]")
        } else {
            format!("{line_no}-{line_text}… [truncated]")
        };
    }
    if use_hashline {
        format_hashline_line(u64::from(line_no), line_text)
    } else if is_match {
        format!("{line_no}:{line_text}")
    } else {
        format!("{line_no}-{line_text}")
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal broker grep post-processing helper passing invocation parameters directly"
)]
pub(crate) async fn process_broker_grep_response(
    resp: HostFsGrepResponse,
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    relative_path: &RelativeResourcePath,
    compiled_regex: &Regex,
    filter_set: &GlobFilterSet,
    line_ranges: Option<&[LineRange]>,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<SearchCollection, SdkError> {
    let mut matches = Vec::new();
    for hit in resp.matches {
        let rel_str = hit.relative_path.as_str();
        let rel_for_glob = strip_scope_prefix(relative_path, rel_str).unwrap_or(rel_str);
        let is_explicit_file = !relative_path.is_root() && rel_str == relative_path.as_str();
        if !is_explicit_file && has_hidden_component(rel_for_glob) {
            continue;
        }
        if !filter_set.matches(rel_for_glob) {
            continue;
        }
        let line_no = u32::try_from(hit.line_number).unwrap_or(u32::MAX);
        if let Some(ranges) = line_ranges {
            if !is_line_in_ranges(line_no, ranges) {
                continue;
            }
        }
        let column = hit.column.or_else(|| {
            compiled_regex
                .find(&hit.line_text)
                .and_then(|found| u32::try_from(found.start()).ok())
        });
        let (line_text, locally_truncated) = truncate_grep_line(&hit.line_text);
        // Brokers also cap returned lines at `MAX_GREP_LINE_BYTES`; treat lines reaching the cap
        // as potentially truncated fail-closed unless full file text later proves otherwise.
        let line_truncated = locally_truncated || hit.line_text.len() >= MAX_GREP_LINE_BYTES;
        matches.push(RawMatch {
            relative_path: hit.relative_path,
            line_number: line_no,
            column,
            line_text,
            line_truncated,
        });
    }

    let gitignore_hint = if matches.is_empty() {
        probe_broker_gitignore_hint(ctx, root_handle, relative_path, epochs).await?
    } else {
        None
    };

    let is_single_file = !relative_path.is_root()
        && matches
            .iter()
            .all(|item| item.relative_path.as_str() == relative_path.as_str());

    Ok(SearchCollection {
        matches,
        files_scanned: resp.files_scanned,
        backend_truncated: resp.truncated,
        gitignore_hint,
        is_single_file_target: is_single_file,
    })
}
