//! Confined local scanning and broker helper routines for [`crate::GrepTool`].

use std::collections::BTreeMap;

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
};
use oms_platform_fs_safe::{DEFAULT_WALK_MAX_DEPTH, EntryKind, SafeDir, WalkConfig, walk_confined};
use oms_sdk::{HostFsReadRequest, SdkError, ToolExecutionContext};
use regex::{Regex, RegexBuilder};

use crate::{
    MAX_READ_BYTES_CAP,
    glob::map_fs_safe_error,
    glob_filter::{GlobFilterSet, strip_scope_prefix, top_level_sibling_exclusions},
    grep::MAX_GREP_FILE_BYTES,
    hashline::normalize_lf_no_bom,
    read_selector::{LineRange, is_line_in_ranges, parse_line_ranges, split_path_and_selector},
};

/// Maximum pattern byte length accepted by `grep` (`CS-37`).
const MAX_GREP_PATTERN_BYTES: usize = 4096;

/// Compiled regex size ceiling (`CS-37`).
const MAX_REGEX_SIZE_BYTES: usize = 2 * 1024 * 1024;

/// Compiled regex DFA size ceiling (`CS-37`).
const MAX_REGEX_DFA_SIZE_BYTES: usize = 2 * 1024 * 1024;

/// Maximum total matches collected across all files during a confined local walk (`CS-37`).
const LOCAL_GREP_COLLECT_CAP: usize = 2000;

/// Maximum files scanned during a confined local walk (`CS-37`).
const LOCAL_GREP_WALK_ENTRIES: usize = 10_000;

/// Maximum files scanned during a zero-hit `.gitignore` probe (`CS-37`).
const GITIGNORE_PROBE_WALK_ENTRIES: usize = 2000;

/// Maximum bytes sniffed at file start to skip binary files during confined local grep.
const BINARY_SNIFF_BYTES: usize = 8192;

#[derive(Debug, Clone)]
pub(crate) struct RawMatch {
    pub(crate) relative_path: String,
    pub(crate) line_number: u32,
    pub(crate) column: Option<u32>,
    pub(crate) line_text: String,
}

pub(crate) struct SearchCollection {
    pub(crate) matches: Vec<RawMatch>,
    pub(crate) file_texts: BTreeMap<String, String>,
    pub(crate) files_scanned: u64,
    pub(crate) backend_truncated: bool,
    pub(crate) gitignore_hint: Option<String>,
    pub(crate) is_single_file_target: bool,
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

pub(crate) fn run_local_confined_grep(
    safe_dir: &SafeDir,
    scope_path: &RelativeResourcePath,
    regex: &Regex,
    filter_set: &GlobFilterSet,
    line_ranges: Option<&[LineRange]>,
    include_hidden: bool,
    respect_gitignore: bool,
) -> Result<SearchCollection, SdkError> {
    if !scope_path.is_root() {
        let stat = safe_dir
            .stat_entry(scope_path.as_str())
            .map_err(map_fs_safe_error)?;
        if stat.kind == EntryKind::File {
            let mut matches = Vec::new();
            let mut file_texts = BTreeMap::new();
            let files_scanned = if filter_set.matches(scope_path.as_str()) {
                scan_confined_file(
                    safe_dir,
                    scope_path.as_str(),
                    regex,
                    line_ranges,
                    &mut matches,
                    &mut file_texts,
                    LOCAL_GREP_COLLECT_CAP,
                )?;
                1
            } else {
                0
            };
            let truncated = matches.len() >= LOCAL_GREP_COLLECT_CAP;
            return Ok(SearchCollection {
                matches,
                file_texts,
                files_scanned,
                backend_truncated: truncated,
                gitignore_hint: None,
                is_single_file_target: true,
            });
        }
        if stat.kind != EntryKind::Directory {
            return Err(SdkError::InvalidArgument(format!(
                "grep target `{}` is neither a regular file nor a directory",
                scope_path.as_str()
            )));
        }
    }

    let scan = walk_and_scan_confined_dir(
        safe_dir,
        scope_path,
        regex,
        filter_set,
        line_ranges,
        include_hidden,
        respect_gitignore,
        LOCAL_GREP_WALK_ENTRIES,
        LOCAL_GREP_COLLECT_CAP,
    )?;

    let gitignore_hint = if scan.matches.is_empty() && respect_gitignore {
        probe_local_gitignore_hint(
            safe_dir,
            scope_path,
            regex,
            filter_set,
            line_ranges,
            include_hidden,
        )
    } else {
        None
    };

    Ok(SearchCollection {
        matches: scan.matches,
        file_texts: scan.file_texts,
        files_scanned: scan.files_scanned,
        backend_truncated: scan.truncated,
        gitignore_hint,
        is_single_file_target: false,
    })
}

struct DirScanOutcome {
    matches: Vec<RawMatch>,
    file_texts: BTreeMap<String, String>,
    files_scanned: u64,
    truncated: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "confined directory scan takes explicit bounded parameters without ambient state"
)]
fn walk_and_scan_confined_dir(
    safe_dir: &SafeDir,
    scope_dir: &RelativeResourcePath,
    regex: &Regex,
    filter_set: &GlobFilterSet,
    line_ranges: Option<&[LineRange]>,
    include_hidden: bool,
    respect_gitignore: bool,
    walk_max_entries: usize,
    match_cap: usize,
) -> Result<DirScanOutcome, SdkError> {
    let mut exclude_patterns = top_level_sibling_exclusions(safe_dir, scope_dir);
    if scope_dir.is_root() {
        exclude_patterns.extend(filter_set.walk_exclude_patterns());
    }

    let config = WalkConfig {
        max_depth: DEFAULT_WALK_MAX_DEPTH,
        max_entries: walk_max_entries,
        follow_symlinks: false,
        include_hidden,
        exclude_patterns,
        respect_gitignore_names: respect_gitignore,
    };

    let mut report = walk_confined(safe_dir, &config).map_err(map_fs_safe_error)?;
    report.sort_by_path();

    let mut matches = Vec::new();
    let mut file_texts = BTreeMap::new();
    let mut files_scanned: u64 = 0;
    let mut truncated = report.truncated;

    for entry in report.entries {
        if entry.file_type != EntryKind::File {
            continue;
        }
        let Some(rel_under_scope) = strip_scope_prefix(scope_dir, &entry.rel_path) else {
            continue;
        };
        if !filter_set.matches(rel_under_scope) {
            continue;
        }
        files_scanned = files_scanned.saturating_add(1);
        scan_confined_file(
            safe_dir,
            &entry.rel_path,
            regex,
            line_ranges,
            &mut matches,
            &mut file_texts,
            match_cap,
        )?;
        if matches.len() >= match_cap {
            truncated = true;
            break;
        }
    }

    Ok(DirScanOutcome {
        matches,
        file_texts,
        files_scanned,
        truncated,
    })
}

fn scan_confined_file(
    safe_dir: &SafeDir,
    rel_path: &str,
    regex: &Regex,
    line_ranges: Option<&[LineRange]>,
    out_matches: &mut Vec<RawMatch>,
    file_texts: &mut BTreeMap<String, String>,
    match_cap: usize,
) -> Result<(), SdkError> {
    let read = match safe_dir.read_file_bounded(rel_path, MAX_GREP_FILE_BYTES) {
        Ok(bounded) => bounded,
        Err(oms_platform_fs_safe::FsSafeError::NotFound { .. }) => return Ok(()),
        Err(err) => return Err(map_fs_safe_error(err)),
    };

    if read.truncated || looks_binary(&read.bytes) {
        return Ok(());
    }
    let Ok(raw_utf8) = String::from_utf8(read.bytes) else {
        return Ok(());
    };
    let lf_text = normalize_lf_no_bom(&raw_utf8);
    let mut file_had_match = false;

    for (idx, line) in lf_text.lines().enumerate() {
        let line_no = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
        if let Some(ranges) = line_ranges {
            if !is_line_in_ranges(line_no, ranges) {
                continue;
            }
        }
        if let Some(found) = regex.find(line) {
            file_had_match = true;
            out_matches.push(RawMatch {
                relative_path: rel_path.to_owned(),
                line_number: line_no,
                column: u32::try_from(found.start()).ok(),
                line_text: line.to_owned(),
            });
            if out_matches.len() >= match_cap {
                break;
            }
        }
    }

    if file_had_match {
        file_texts.insert(rel_path.to_owned(), lf_text);
    }
    Ok(())
}

pub(crate) fn probe_local_gitignore_hint(
    safe_dir: &SafeDir,
    scope_dir: &RelativeResourcePath,
    regex: &Regex,
    filter_set: &GlobFilterSet,
    line_ranges: Option<&[LineRange]>,
    include_hidden: bool,
) -> Option<String> {
    let Ok(scan) = walk_and_scan_confined_dir(
        safe_dir,
        scope_dir,
        regex,
        filter_set,
        line_ranges,
        include_hidden,
        false,
        GITIGNORE_PROBE_WALK_ENTRIES,
        1,
    ) else {
        return None;
    };
    let first = scan.matches.first()?;
    Some(format!(
        "Gitignored files match (e.g. `{}`); pass `respect_gitignore: false` to search them.",
        first.relative_path
    ))
}

pub(crate) async fn probe_broker_gitignore_hint(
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
            "Note: `.gitignore` rules are active; pass `respect_gitignore: false` to search ignored files."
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
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<Option<String>, SdkError> {
    let mut raw_bytes = Vec::new();
    loop {
        let remaining = MAX_GREP_FILE_BYTES.saturating_sub(raw_bytes.len());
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
            Err(SdkError::StaleEpoch(msg)) => return Err(SdkError::StaleEpoch(msg)),
            Err(_) => return Ok(None),
        };
        let is_empty = resp.content.is_empty();
        raw_bytes.extend_from_slice(&resp.content);
        if usize::try_from(resp.total_size).map_or(true, |total| total > MAX_GREP_FILE_BYTES)
            || raw_bytes.len() > MAX_GREP_FILE_BYTES
        {
            return Ok(None);
        }
        if resp.eof || is_empty {
            break;
        }
    }
    if looks_binary(&raw_bytes) {
        return Ok(None);
    }
    let Ok(text) = String::from_utf8(raw_bytes) else {
        return Ok(None);
    };
    Ok(Some(normalize_lf_no_bom(&text)))
}

fn looks_binary(bytes: &[u8]) -> bool {
    let probe = bytes
        .get(..bytes.len().min(BINARY_SNIFF_BYTES))
        .unwrap_or(bytes);
    probe.contains(&0)
}

pub(crate) fn has_hidden_component(rel_path: &str) -> bool {
    rel_path
        .split('/')
        .any(|segment| segment.starts_with('.') && segment.len() > 1)
}

pub(crate) fn is_fs_grep_unsupported(error: &SdkError) -> bool {
    matches!(error, SdkError::CapabilityDenied(msg) if msg.contains("fs_grep is not supported"))
}
