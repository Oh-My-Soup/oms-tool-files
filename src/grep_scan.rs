//! Confined local scanning, broker authorization, and bounded file helpers for [`crate::GrepTool`].

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
    ToolInvocation,
};
use oms_platform_fs_safe::{EntryKind, SafeDir};
use oms_sdk::{
    HostFsGrepResponse, HostFsListRequest, HostFsReadRequest, SdkError, ToolExecutionContext,
    fs_grant::authorize_fs_grep,
};
use regex::{Regex, RegexBuilder};

use crate::{
    MAX_READ_BYTES_CAP,
    glob::map_fs_safe_error,
    glob_filter::{
        AuthorizedWalkParams, GlobFilterSet, has_hidden_component, strip_scope_prefix,
        walk_confined_authorized,
    },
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

/// Maximum total matches collected across all files during a confined local walk (`CS-37`).
const LOCAL_GREP_COLLECT_CAP: usize = 2000;

/// Maximum files scanned during a confined local walk (`CS-37`).
const LOCAL_GREP_WALK_ENTRIES: usize = 10_000;

/// Maximum files scanned during a zero-hit `.gitignore` probe (`CS-37`).
const GITIGNORE_PROBE_WALK_ENTRIES: usize = 2000;

/// Maximum bytes sniffed at file start to skip binary files during confined local grep.
const BINARY_SNIFF_BYTES: usize = 8192;

/// Maximum sequential `fs_read` chunks issued per file before treating it as oversized (`CS-37`).
const MAX_BROKER_READ_CHUNKS: usize = 64;

#[derive(Debug, Clone)]
pub(crate) struct RawMatch {
    pub(crate) relative_path: String,
    pub(crate) line_number: u32,
    pub(crate) column: Option<u32>,
    pub(crate) line_text: String,
}

pub(crate) struct SearchCollection {
    pub(crate) matches: Vec<RawMatch>,
    pub(crate) files_scanned: u64,
    pub(crate) backend_truncated: bool,
    pub(crate) gitignore_hint: Option<String>,
    pub(crate) is_single_file_target: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuthorizedLocalScope {
    /// `fs_list(scope_path)` succeeded; target may be a directory (or a regular file if a mock
    /// `fs_list` does not inspect on-disk entry types).
    ListAllowed,
    /// `fs_list(scope_path)` mapped `NotADirectory` to `InvalidArgument` after revalidating
    /// epochs and root handle; target must be read via `fs_read`.
    SingleFile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BrokerReadErrorMode {
    /// Propagate every error including `NotFound` and `InvalidArgument` (single-file target).
    Strict,
    /// Skip `NotFound` (file disappeared concurrently during traversal or before context load);
    /// fail closed on `CapabilityDenied`, `StaleEpoch`, `Cancelled`, and all other errors.
    SkipMissing,
}

/// Truncate a single grep match/context line to [`MAX_GREP_LINE_BYTES`] on a UTF-8 char boundary.
pub(crate) fn truncate_grep_line(line: &str) -> String {
    if line.len() <= MAX_GREP_LINE_BYTES {
        return line.to_owned();
    }
    let mut end = MAX_GREP_LINE_BYTES;
    while end > 0 && !line.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    line.get(..end).unwrap_or_default().to_owned()
}

/// Prove live fencing epochs, `root_handle`, and broker list grants via `ctx.host_caps`
/// BEFORE touching any confined local [`SafeDir`].
async fn authorize_local_grep(
    invocation: &ToolInvocation,
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    scope_path: &RelativeResourcePath,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<AuthorizedLocalScope, SdkError> {
    if !invocation.granted_capabilities.is_empty()
        && !authorize_fs_grep(
            &invocation.granted_capabilities,
            root_handle,
            scope_path,
            Some(MAX_GREP_FILE_BYTES as u64),
        )
    {
        return Err(SdkError::CapabilityDenied(format!(
            "grep under `{}` on root `{root_handle}` denied by granted capabilities",
            scope_path.as_str()
        )));
    }
    if scope_path.is_root() {
        ctx.host_caps
            .fs_list(HostFsListRequest {
                root_handle: root_handle.clone(),
                relative_path: scope_path.clone(),
                max_entries: 1,
                lease_epoch: epochs.0,
                policy_epoch: epochs.1,
                capability_epoch: epochs.2,
            })
            .await?;
        return Ok(AuthorizedLocalScope::ListAllowed);
    }
    match ctx
        .host_caps
        .fs_list(HostFsListRequest {
            root_handle: root_handle.clone(),
            relative_path: scope_path.clone(),
            max_entries: 1,
            lease_epoch: epochs.0,
            policy_epoch: epochs.1,
            capability_epoch: epochs.2,
        })
        .await
    {
        Ok(_) => Ok(AuthorizedLocalScope::ListAllowed),
        Err(SdkError::InvalidArgument(_)) => {
            // Target may be a single regular file (brokers map NotADirectory to InvalidArgument
            // only after revalidating fencing epochs and root_handle). The caller immediately
            // reads the file via `ctx.host_caps.fs_read` with full bounded chunk size.
            Ok(AuthorizedLocalScope::SingleFile)
        }
        Err(err) => Err(err),
    }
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

/// Run a confined local `grep` search where:
/// - `SafeDir` is used strictly for confined path discovery (with every visited directory
///   authorized via `ctx.host_caps.fs_list` BEFORE opening it), and
/// - EVERY regular file's content is read strictly through `ctx.host_caps.fs_read` BEFORE
///   evaluating the regex (`R13`, `B3`, `CS-34`).
#[expect(
    clippy::too_many_arguments,
    reason = "authorized local grep takes explicit invocation and broker parameters without ambient state"
)]
pub(crate) async fn run_local_confined_grep(
    invocation: &ToolInvocation,
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    safe_dir: &SafeDir,
    scope_path: &RelativeResourcePath,
    regex: &Regex,
    filter_set: &GlobFilterSet,
    line_ranges: Option<&[LineRange]>,
    include_hidden: bool,
    respect_gitignore: bool,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<SearchCollection, SdkError> {
    let scope_kind = authorize_local_grep(invocation, ctx, root_handle, scope_path, epochs).await?;

    let is_single_file = match scope_kind {
        AuthorizedLocalScope::SingleFile => true,
        AuthorizedLocalScope::ListAllowed if !scope_path.is_root() => {
            let stat = safe_dir
                .stat_entry(scope_path.as_str())
                .map_err(map_fs_safe_error)?;
            match stat.kind {
                EntryKind::File => true,
                EntryKind::Directory => false,
                EntryKind::Symlink | EntryKind::Other => {
                    return Err(SdkError::InvalidArgument(format!(
                        "grep target `{}` is neither a regular file nor a directory",
                        scope_path.as_str()
                    )));
                }
            }
        }
        AuthorizedLocalScope::ListAllowed => false,
    };

    if is_single_file {
        // Always read via `ctx.host_caps.fs_read` BEFORE checking `filter_set` or regex so
        // broker read denials, `max_read_bytes` limits, and stale epochs always fail closed.
        let maybe_text = read_utf8_via_broker(
            ctx,
            root_handle,
            scope_path,
            MAX_GREP_FILE_BYTES,
            epochs,
            BrokerReadErrorMode::Strict,
        )
        .await?;
        let mut matches = Vec::new();
        let files_scanned = if filter_set.matches(scope_path.as_str()) {
            if let Some(lf_text) = maybe_text {
                scan_utf8_text(
                    scope_path.as_str(),
                    &lf_text,
                    regex,
                    line_ranges,
                    &mut matches,
                    LOCAL_GREP_COLLECT_CAP,
                );
            }
            1
        } else {
            0
        };
        let truncated = matches.len() >= LOCAL_GREP_COLLECT_CAP;
        return Ok(SearchCollection {
            matches,
            files_scanned,
            backend_truncated: truncated,
            gitignore_hint: None,
            is_single_file_target: true,
        });
    }

    let scan = walk_and_scan_confined_dir(
        ctx,
        root_handle,
        safe_dir,
        scope_path,
        regex,
        filter_set,
        line_ranges,
        include_hidden,
        respect_gitignore,
        LOCAL_GREP_WALK_ENTRIES,
        LOCAL_GREP_COLLECT_CAP,
        epochs,
    )
    .await?;

    let gitignore_hint = if scan.matches.is_empty() && respect_gitignore {
        probe_local_gitignore_hint(
            ctx,
            root_handle,
            safe_dir,
            scope_path,
            regex,
            filter_set,
            line_ranges,
            include_hidden,
            epochs,
        )
        .await?
    } else {
        None
    };

    Ok(SearchCollection {
        matches: scan.matches,
        files_scanned: scan.files_scanned,
        backend_truncated: scan.truncated,
        gitignore_hint,
        is_single_file_target: false,
    })
}

struct DirScanOutcome {
    matches: Vec<RawMatch>,
    files_scanned: u64,
    truncated: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "authorized confined directory scan takes explicit bounded parameters without ambient state"
)]
async fn walk_and_scan_confined_dir(
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    safe_dir: &SafeDir,
    scope_dir: &RelativeResourcePath,
    regex: &Regex,
    filter_set: &GlobFilterSet,
    line_ranges: Option<&[LineRange]>,
    include_hidden: bool,
    respect_gitignore: bool,
    walk_max_entries: usize,
    match_cap: usize,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<DirScanOutcome, SdkError> {
    let walk_excludes = if scope_dir.is_root() {
        filter_set.walk_exclude_patterns()
    } else {
        Vec::new()
    };

    let mut report = walk_confined_authorized(
        ctx,
        safe_dir,
        &AuthorizedWalkParams {
            root_handle,
            scope_dir,
            exclude_patterns: &walk_excludes,
            include_hidden,
            respect_gitignore,
            max_entries: walk_max_entries,
            max_depth_below_scope: None,
            epochs,
        },
    )
    .await?;
    report.sort_by_path();

    let mut matches = Vec::new();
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
        if entry.byte_len > MAX_GREP_FILE_BYTES as u64 {
            continue;
        }
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "grep cancelled during file scan".into(),
            ));
        }
        let rel_path = RelativeResourcePath::parse(&entry.rel_path).map_err(|err| {
            SdkError::CapabilityDenied(format!(
                "cannot authorize confined file `{}`: {err}",
                entry.rel_path
            ))
        })?;
        // Read file contents strictly via `ctx.host_caps.fs_read` BEFORE matching the regex so
        // unauthorized files are never read from `SafeDir` and cannot create a content-existence
        // oracle.
        let Some(lf_text) = read_utf8_via_broker(
            ctx,
            root_handle,
            &rel_path,
            MAX_GREP_FILE_BYTES,
            epochs,
            BrokerReadErrorMode::SkipMissing,
        )
        .await?
        else {
            continue;
        };
        files_scanned = files_scanned.saturating_add(1);
        scan_utf8_text(
            &entry.rel_path,
            &lf_text,
            regex,
            line_ranges,
            &mut matches,
            match_cap,
        );
        if matches.len() >= match_cap {
            truncated = true;
            break;
        }
    }

    Ok(DirScanOutcome {
        matches,
        files_scanned,
        truncated,
    })
}

fn scan_utf8_text(
    rel_path: &str,
    lf_text: &str,
    regex: &Regex,
    line_ranges: Option<&[LineRange]>,
    out_matches: &mut Vec<RawMatch>,
    match_cap: usize,
) {
    for (idx, line) in lf_text.lines().enumerate() {
        let line_no = u32::try_from(idx.saturating_add(1)).unwrap_or(u32::MAX);
        if let Some(ranges) = line_ranges {
            if !is_line_in_ranges(line_no, ranges) {
                continue;
            }
        }
        if let Some(found) = regex.find(line) {
            out_matches.push(RawMatch {
                relative_path: rel_path.to_owned(),
                line_number: line_no,
                column: u32::try_from(found.start()).ok(),
                line_text: truncate_grep_line(line),
            });
            if out_matches.len() >= match_cap {
                break;
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-hit gitignore probe forwards bounded scan parameters"
)]
async fn probe_local_gitignore_hint(
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    safe_dir: &SafeDir,
    scope_dir: &RelativeResourcePath,
    regex: &Regex,
    filter_set: &GlobFilterSet,
    line_ranges: Option<&[LineRange]>,
    include_hidden: bool,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<Option<String>, SdkError> {
    let scan = match walk_and_scan_confined_dir(
        ctx,
        root_handle,
        safe_dir,
        scope_dir,
        regex,
        filter_set,
        line_ranges,
        include_hidden,
        false,
        GITIGNORE_PROBE_WALK_ENTRIES,
        1,
        epochs,
    )
    .await
    {
        Ok(outcome) => outcome,
        Err(SdkError::StaleEpoch(msg)) => return Err(SdkError::StaleEpoch(msg)),
        Err(SdkError::Cancelled(msg)) => return Err(SdkError::Cancelled(msg)),
        Err(_) => return Ok(None),
    };
    let Some(first) = scan.matches.first() else {
        return Ok(None);
    };
    Ok(Some(format!(
        "Gitignored files match (e.g. `{}`); pass `respect_gitignore: false` to search them.",
        first.relative_path
    )))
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
) -> Result<Option<String>, SdkError> {
    read_utf8_via_broker(
        ctx,
        root_handle,
        relative_path,
        max_file_bytes,
        epochs,
        BrokerReadErrorMode::SkipMissing,
    )
    .await
}

async fn read_utf8_via_broker(
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    relative_path: &RelativeResourcePath,
    max_file_bytes: usize,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
    error_mode: BrokerReadErrorMode,
) -> Result<Option<String>, SdkError> {
    if max_file_bytes == 0 {
        return Ok(None);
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
            Err(SdkError::NotFound(_)) if error_mode == BrokerReadErrorMode::SkipMissing => {
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        let is_empty = resp.content.is_empty();
        raw_bytes.extend_from_slice(&resp.content);
        if usize::try_from(resp.total_size).map_or(true, |total| total > byte_limit)
            || raw_bytes.len() > byte_limit
            || (resp.total_size > 0 && (raw_bytes.len() as u64) > resp.total_size)
        {
            return Ok(None);
        }
        if resp.eof {
            reached_eof = true;
            break;
        }
        if is_empty {
            return Ok(None);
        }
    }

    if !reached_eof || looks_binary(&raw_bytes) {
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

pub(crate) fn format_grep_row(
    use_hashline: bool,
    line_no: u32,
    is_match: bool,
    line_text: &str,
) -> String {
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
    include_hidden: bool,
    respect_gitignore: bool,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<SearchCollection, SdkError> {
    let mut matches = Vec::new();
    for hit in resp.matches {
        let rel_str = hit.relative_path.as_str();
        let rel_for_glob = strip_scope_prefix(relative_path, rel_str).unwrap_or(rel_str);
        let is_explicit_file = !relative_path.is_root() && rel_str == relative_path.as_str();
        if !include_hidden && !is_explicit_file && has_hidden_component(rel_for_glob) {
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
        matches.push(RawMatch {
            relative_path: rel_str.to_owned(),
            line_number: line_no,
            column,
            line_text: truncate_grep_line(&hit.line_text),
        });
    }

    let gitignore_hint = if matches.is_empty() && respect_gitignore {
        probe_broker_gitignore_hint(ctx, root_handle, relative_path, epochs).await?
    } else {
        None
    };

    let is_single_file = !relative_path.is_root()
        && matches
            .iter()
            .all(|item| item.relative_path == relative_path.as_str());

    Ok(SearchCollection {
        matches,
        files_scanned: resp.files_scanned,
        backend_truncated: resp.truncated,
        gitignore_hint,
        is_single_file_target: is_single_file,
    })
}

pub(crate) fn is_fs_grep_unsupported(error: &SdkError) -> bool {
    matches!(error, SdkError::CapabilityDenied(msg) if msg.contains("fs_grep is not supported"))
}
