//! Shared glob inclusion/exclusion pattern parsing, validation, and broker-authorized confined
//! walk helpers (`walk_confined_authorized`) for `glob`, `grep`, and `tree`.

use std::collections::BTreeSet;

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
};
use oms_platform_fs_safe::{
    DEFAULT_WALK_MAX_DEPTH, EntryKind, SafeDir, WalkConfig, WalkLimitReason, WalkReport,
    glob_match, walk_confined,
};
use oms_sdk::{HostFsListRequest, SdkError, ToolExecutionContext};

use crate::glob::map_fs_safe_error;

/// Maximum UTF-8 byte length accepted for a single glob pattern (`CS-37`).
pub const MAX_GLOB_PATTERN_BYTES: usize = 4096;

/// Maximum number of glob / exclusion patterns accepted in one tool invocation (`CS-37`).
pub const MAX_GLOB_PATTERNS_COUNT: usize = 64;

/// Maximum brace nesting depth `{a,{b,c}}` allowed in a glob pattern (matches `oms-platform-fs-safe`).
const MAX_GLOB_BRACE_DEPTH: usize = 16;

/// Maximum Thompson NFA states allowed for a compiled glob pattern (matches `oms-platform-fs-safe`).
const MAX_GLOB_NFA_STATES: usize = 8_192;

/// Maximum top-level directory entries inspected when building sibling exclusions for a
/// scoped confined subdirectory walk.
const MAX_TOP_LEVEL_SIBLING_EXCLUSIONS: usize = 4096;
/// Parsed positive include globs and negative `!glob` exclusions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobFilterSet {
    /// Positive include globs (empty means match every path).
    pub includes: Vec<String>,
    /// Positive forms of `!glob` exclusion patterns (a path matching any of these is excluded).
    pub excludes: Vec<String>,
}

impl GlobFilterSet {
    /// Parse raw glob strings (supporting `;`-delimited lists outside `{...}` braces and `[...]`
    /// character classes, plus leading `!` exclusions) and validate every pattern fail-closed.
    pub fn parse(
        inline_spec: Option<&str>,
        extra_globs: Option<&[String]>,
        extra_excludes: Option<&[String]>,
    ) -> Result<Self, SdkError> {
        let mut includes = Vec::new();
        let mut excludes = Vec::new();

        if let Some(spec) = inline_spec {
            for token in split_glob_tokens(spec) {
                classify_pattern_token(token, &mut includes, &mut excludes)?;
            }
        }
        if let Some(list) = extra_globs {
            for raw in list {
                for token in split_glob_tokens(raw) {
                    classify_pattern_token(token, &mut includes, &mut excludes)?;
                }
            }
        }
        if let Some(list) = extra_excludes {
            for raw in list {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let positive = trimmed.strip_prefix('!').unwrap_or(trimmed);
                validate_glob_pattern(positive)?;
                excludes.push(positive.to_owned());
            }
        }

        let total = includes.len().saturating_add(excludes.len());
        if total > MAX_GLOB_PATTERNS_COUNT {
            return Err(SdkError::InvalidArgument(format!(
                "too many glob patterns ({total} exceeds maximum of {MAX_GLOB_PATTERNS_COUNT})"
            )));
        }

        Ok(Self { includes, excludes })
    }

    /// Returns a single positive include glob suitable for forwarding to `HostFsGrepRequest::path_glob`
    /// when exactly one include pattern was supplied.
    pub fn single_include(&self) -> Option<&str> {
        if self.includes.len() == 1 {
            self.includes.first().map(String::as_str)
        } else {
            None
        }
    }

    /// Build a full-relative-path glob pattern suitable for [`oms_sdk::HostFsGlobRequest::pattern`].
    ///
    /// Brokers such as `oms-security-runtime::fs_broker::search::glob_under_root` match
    /// `HostFsGlobRequest::pattern` against full paths relative to `relative_path`, so slash-less
    /// patterns like `"*.rs"` are expanded to `"**/*.rs"` and redundant leading `"./"` or `"/"`
    /// prefixes are stripped. When zero or multiple include patterns are present, returns `"**/*"`
    /// so local post-filtering applies all includes accurately.
    pub(crate) fn broker_glob_pattern(&self) -> String {
        self.broker_grep_path_glob()
            .unwrap_or_else(|| "**/*".to_owned())
    }

    /// Build a normalized single-pattern filter suitable for
    /// [`oms_sdk::HostFsGrepRequest::path_glob`], or `None` when zero/multiple includes exist or
    /// prefix expansion would exceed `oms-platform-fs-safe` byte/NFA limits.
    pub(crate) fn broker_grep_path_glob(&self) -> Option<String> {
        let raw = self.single_include()?;
        let normalized = normalize_glob_pattern_str(raw);
        if normalized.is_empty() {
            return None;
        }
        let candidate = if !normalized.contains('/') && normalized != "**" {
            format!("**/{normalized}")
        } else {
            normalized.to_owned()
        };
        is_walk_compatible_glob_pattern(&candidate).then_some(candidate)
    }

    /// Returns `true` when any exclusion patterns (`!glob` / `exclude`) are configured.
    pub(crate) const fn has_exclusions(&self) -> bool {
        !self.excludes.is_empty()
    }

    /// Returns `true` when `rel_path` (treated as a non-directory entry) matches at least one
    /// include pattern (or `includes` is empty) and does NOT match any exclusion pattern.
    ///
    /// Use [`Self::matches_entry`] when the caller knows whether `rel_path` is a directory so
    /// trailing-slash directory-only exclusions (such as `foo/`) apply identically to
    /// `walk_confined`.
    pub fn matches(&self, rel_path: &str) -> bool {
        self.matches_entry(rel_path, false)
    }

    /// Returns `true` when `rel_path` (with `is_dir` indicating whether the leaf entry is a
    /// directory) matches at least one include pattern (or `includes` is empty) and does NOT
    /// match any exclusion pattern.
    pub fn matches_entry(&self, rel_path: &str, is_dir: bool) -> bool {
        let included = if self.includes.is_empty() {
            true
        } else {
            self.includes
                .iter()
                .any(|pattern| matches_include_pattern(pattern, rel_path))
        };
        if !included {
            return false;
        }
        !self
            .excludes
            .iter()
            .any(|pattern| matches_exclude_pattern(pattern, rel_path, is_dir))
    }

    /// Convert exclusions into `oms_platform_fs_safe::WalkConfig::exclude_patterns` format
    /// (positive exclude rules without leading `!`, redundant `./`, or repeated boundary slashes,
    /// preserving a single leading `/` for anchored rules and a single trailing `/` for
    /// directory-only rules).
    pub fn walk_exclude_patterns(&self) -> Vec<String> {
        self.excludes
            .iter()
            .filter_map(|pattern| {
                let shape = parse_exclude_shape(pattern);
                if shape.core.is_empty() {
                    return None;
                }
                let prefix = if shape.anchored { "/" } else { "" };
                let suffix = if shape.dir_only { "/" } else { "" };
                Some(format!("{prefix}{}{suffix}", shape.core))
            })
            .collect()
    }
}

fn classify_pattern_token(
    token: &str,
    includes: &mut Vec<String>,
    excludes: &mut Vec<String>,
) -> Result<(), SdkError> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    if let Some(rest) = trimmed.strip_prefix('!') {
        if rest.is_empty() {
            return Err(SdkError::InvalidArgument(
                "exclusion glob `!` must not be empty".into(),
            ));
        }
        validate_glob_pattern(rest)?;
        excludes.push(rest.to_owned());
    } else {
        validate_glob_pattern(trimmed)?;
        includes.push(trimmed.to_owned());
    }
    Ok(())
}

/// Split `;`-separated glob patterns without splitting inside `{a,b}` brace groups or `[...]`
/// character classes.
fn split_glob_tokens(input: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut brace_depth: usize = 0;
    let mut in_class = false;
    let mut class_first = false;
    let mut start: usize = 0;
    let mut escaped = false;

    let mut chars = input.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if in_class {
            if ch == ']' && !class_first {
                in_class = false;
            }
            class_first = false;
            continue;
        }
        match ch {
            '[' => {
                in_class = true;
                class_first = true;
                // A `]` directly after the negation is still a member of the class.
                let _ = chars.next_if(|(_, next)| matches!(next, '!' | '^'));
            }
            '{' => brace_depth = brace_depth.saturating_add(1),
            '}' => brace_depth = brace_depth.saturating_sub(1),
            ';' if brace_depth == 0 => {
                if let Some(segment) = input.get(start..idx) {
                    tokens.push(segment);
                }
                start = idx.saturating_add(1);
            }
            _ => {}
        }
    }
    if let Some(tail) = input.get(start..) {
        tokens.push(tail);
    }
    tokens
}

/// Parsed structural modifiers of a positive exclusion pattern.
struct ExcludePatternShape<'pat> {
    anchored: bool,
    dir_only: bool,
    core: &'pat str,
}

/// Strip redundant leading `./` prefixes and extract anchored (leading `/`), directory-only
/// (trailing `/`), and core glob text from a positive exclusion pattern.
fn parse_exclude_shape(pattern: &str) -> ExcludePatternShape<'_> {
    let mut trimmed = pattern;
    while let Some(rest) = trimmed.strip_prefix("./") {
        trimmed = rest;
    }
    let dir_only = trimmed.ends_with('/');
    let without_trailing = trimmed.trim_end_matches('/');
    let anchored = without_trailing.starts_with('/');
    let core = without_trailing.trim_start_matches('/');
    ExcludePatternShape {
        anchored,
        dir_only,
        core,
    }
}

/// Strip redundant leading `./`, leading `/`, and trailing `/` from a glob pattern.
fn normalize_glob_pattern_str(pattern: &str) -> &str {
    parse_exclude_shape(pattern).core
}

/// Returns `true` when `pattern` fits within `oms_platform_fs_safe::walk_confined`'s byte,
/// syntax, brace-depth, character-range, and Thompson NFA state limits.
pub(crate) fn is_walk_compatible_glob_pattern(pattern: &str) -> bool {
    validate_glob_pattern(pattern).is_ok()
}

/// Validate glob syntax, character-class ranges, and Thompson NFA complexity bounds fail-closed,
/// matching `oms_platform_fs_safe::walk_confined` (`CS-34`, `CS-37`).
fn validate_glob_pattern(pattern: &str) -> Result<(), SdkError> {
    if pattern.is_empty() {
        return Err(SdkError::InvalidArgument(
            "glob pattern must not be empty".into(),
        ));
    }
    if pattern.len() > MAX_GLOB_PATTERN_BYTES {
        return Err(SdkError::InvalidArgument(format!(
            "glob pattern length {} exceeds maximum of {MAX_GLOB_PATTERN_BYTES} bytes",
            pattern.len()
        )));
    }
    if pattern.bytes().any(|byte| byte == 0) {
        return Err(SdkError::InvalidArgument(
            "glob pattern must not contain NUL bytes".into(),
        ));
    }
    let normalized = normalize_glob_pattern_str(pattern);
    if normalized.is_empty() {
        return Err(SdkError::InvalidArgument(format!(
            "malformed glob pattern `{pattern}`: pattern must contain a non-empty path segment"
        )));
    }
    if pattern.starts_with('!') || normalized.starts_with('!') {
        return Err(SdkError::InvalidArgument(format!(
            "malformed glob pattern `{pattern}`: unexpected leading `!` (use a single leading `!` for exclusion, or `\\!` for a literal `!`)"
        )));
    }

    // Validate syntax and NFA state budget against the normalized core pattern (matching
    // `oms_platform_fs_safe::walk::glob::GlobNfa::compile` including reversed ranges and state cap).
    let chars: Vec<char> = normalized.chars().collect();
    let mut cursor: usize = 0;
    let mut state_count: usize = 0;
    validate_glob_sequence(&chars, &mut cursor, false, 0, &mut state_count, pattern)?;
    if cursor != chars.len() {
        return Err(SdkError::InvalidArgument(format!(
            "malformed glob pattern `{pattern}`: unexpected trailing token"
        )));
    }
    // Final accept `Match` state emitted by `GlobNfa::compile`.
    reserve_nfa_states(&mut state_count, 1, pattern)?;
    Ok(())
}

fn reserve_nfa_states(
    state_count: &mut usize,
    needed: usize,
    raw_pattern: &str,
) -> Result<(), SdkError> {
    let next = state_count.saturating_add(needed);
    if next > MAX_GLOB_NFA_STATES {
        return Err(SdkError::InvalidArgument(format!(
            "glob pattern `{raw_pattern}` exceeds maximum NFA complexity limit ({MAX_GLOB_NFA_STATES} states)"
        )));
    }
    *state_count = next;
    Ok(())
}

fn validate_glob_sequence(
    chars: &[char],
    cursor: &mut usize,
    stop_at_brace_delim: bool,
    brace_depth: usize,
    state_count: &mut usize,
    raw_pattern: &str,
) -> Result<(), SdkError> {
    let mut has_fragment = false;
    let mut at_segment_boundary = true;

    while let Some(&ch) = chars.get(*cursor) {
        if stop_at_brace_delim && matches!(ch, ',' | '}') {
            break;
        }
        if !stop_at_brace_delim && ch == '}' {
            return Err(SdkError::InvalidArgument(format!(
                "malformed glob pattern `{raw_pattern}`: unmatched `}}`"
            )));
        }
        has_fragment = true;

        at_segment_boundary = match ch {
            '\\' => {
                *cursor = cursor.saturating_add(1);
                let Some(&escaped) = chars.get(*cursor) else {
                    return Err(SdkError::InvalidArgument(format!(
                        "malformed glob pattern `{raw_pattern}`: trailing backslash"
                    )));
                };
                *cursor = cursor.saturating_add(1);
                reserve_nfa_states(state_count, 2, raw_pattern)?;
                escaped == '/'
            }
            '?' => {
                *cursor = cursor.saturating_add(1);
                reserve_nfa_states(state_count, 2, raw_pattern)?;
                false
            }
            '*' => {
                validate_glob_star(chars, cursor, at_segment_boundary, state_count, raw_pattern)?
            }
            '[' => {
                validate_glob_class(chars, cursor, state_count, raw_pattern)?;
                false
            }
            '{' => {
                validate_glob_brace(chars, cursor, brace_depth, state_count, raw_pattern)?;
                false
            }
            literal => {
                *cursor = cursor.saturating_add(1);
                reserve_nfa_states(state_count, 2, raw_pattern)?;
                literal == '/'
            }
        };
    }

    if !has_fragment {
        reserve_nfa_states(state_count, 1, raw_pattern)?;
    }
    Ok(())
}

fn validate_glob_star(
    chars: &[char],
    cursor: &mut usize,
    at_segment_boundary: bool,
    state_count: &mut usize,
    raw_pattern: &str,
) -> Result<bool, SdkError> {
    let mut star_count: usize = 0;
    while chars.get(*cursor) == Some(&'*') {
        star_count = star_count.saturating_add(1);
        *cursor = cursor.saturating_add(1);
    }
    if star_count == 1 {
        reserve_nfa_states(state_count, 3, raw_pattern)?;
        return Ok(false);
    }
    if at_segment_boundary && chars.get(*cursor) == Some(&'/') {
        *cursor = cursor.saturating_add(1);
        reserve_nfa_states(state_count, 6, raw_pattern)?;
        return Ok(true);
    }
    reserve_nfa_states(state_count, 3, raw_pattern)?;
    Ok(false)
}

fn validate_glob_class(
    chars: &[char],
    cursor: &mut usize,
    state_count: &mut usize,
    raw_pattern: &str,
) -> Result<(), SdkError> {
    // Consume '['.
    *cursor = cursor.saturating_add(1);
    if matches!(chars.get(*cursor), Some('!' | '^')) {
        *cursor = cursor.saturating_add(1);
    }

    let mut range_count: usize = 0;
    let mut first = true;
    loop {
        let Some(&ch) = chars.get(*cursor) else {
            return Err(SdkError::InvalidArgument(format!(
                "malformed glob pattern `{raw_pattern}`: unclosed `[`"
            )));
        };
        if ch == ']' && !first {
            *cursor = cursor.saturating_add(1);
            break;
        }
        first = false;
        let low = if ch == '\\' {
            *cursor = cursor.saturating_add(1);
            let Some(&escaped) = chars.get(*cursor) else {
                return Err(SdkError::InvalidArgument(format!(
                    "malformed glob pattern `{raw_pattern}`: trailing backslash"
                )));
            };
            *cursor = cursor.saturating_add(1);
            escaped
        } else {
            *cursor = cursor.saturating_add(1);
            ch
        };

        let is_range = chars.get(*cursor) == Some(&'-')
            && chars
                .get(cursor.saturating_add(1))
                .is_some_and(|next_ch| *next_ch != ']');
        if is_range {
            *cursor = cursor.saturating_add(1);
            let Some(&high_raw) = chars.get(*cursor) else {
                return Err(SdkError::InvalidArgument(format!(
                    "malformed glob pattern `{raw_pattern}`: unclosed `[`"
                )));
            };
            let high = if high_raw == '\\' {
                *cursor = cursor.saturating_add(1);
                let Some(&escaped) = chars.get(*cursor) else {
                    return Err(SdkError::InvalidArgument(format!(
                        "malformed glob pattern `{raw_pattern}`: trailing backslash"
                    )));
                };
                *cursor = cursor.saturating_add(1);
                escaped
            } else {
                *cursor = cursor.saturating_add(1);
                high_raw
            };
            if low > high {
                return Err(SdkError::InvalidArgument(format!(
                    "malformed glob pattern `{raw_pattern}`: reversed character range `{low}-{high}`"
                )));
            }
        }
        range_count = range_count.saturating_add(1);
    }

    if range_count == 0 {
        return Err(SdkError::InvalidArgument(format!(
            "malformed glob pattern `{raw_pattern}`: empty character class"
        )));
    }
    reserve_nfa_states(state_count, 2, raw_pattern)?;
    Ok(())
}

fn validate_glob_brace(
    chars: &[char],
    cursor: &mut usize,
    brace_depth: usize,
    state_count: &mut usize,
    raw_pattern: &str,
) -> Result<(), SdkError> {
    if brace_depth >= MAX_GLOB_BRACE_DEPTH {
        return Err(SdkError::InvalidArgument(format!(
            "malformed glob pattern `{raw_pattern}`: brace nesting exceeds limit"
        )));
    }
    let next_depth = brace_depth.saturating_add(1);
    // Consume '{'.
    *cursor = cursor.saturating_add(1);

    let mut alternatives: usize = 0;
    loop {
        validate_glob_sequence(chars, cursor, true, next_depth, state_count, raw_pattern)?;
        alternatives = alternatives.saturating_add(1);
        match chars.get(*cursor) {
            Some(',') => {
                *cursor = cursor.saturating_add(1);
            }
            Some('}') => {
                *cursor = cursor.saturating_add(1);
                break;
            }
            _ => {
                return Err(SdkError::InvalidArgument(format!(
                    "malformed glob pattern `{raw_pattern}`: unclosed `{{`"
                )));
            }
        }
    }

    // One exit `Jump` plus one `Split` per additional alternative.
    let brace_states = alternatives;
    reserve_nfa_states(state_count, brace_states, raw_pattern)?;
    Ok(())
}

/// Match `rel_path` against a positive include glob `pattern`.
///
/// Patterns without `/` (such as `*.rs` or `Cargo.toml`) match at any depth (equivalent to
/// matching either the full path or the basename), while patterns containing `/` match against
/// the full relative path (supporting `**`, `*`, `?`, `[abc]`, `{a,b}`).
fn matches_include_pattern(pattern: &str, rel_path: &str) -> bool {
    let normalized = normalize_glob_pattern_str(pattern);
    if normalized.is_empty() {
        return false;
    }
    if !normalized.contains('/') {
        let basename = rel_path.rsplit('/').next().unwrap_or(rel_path);
        return glob_match(normalized, basename) || glob_match(normalized, rel_path);
    }
    glob_match(normalized, rel_path)
}

/// Match `rel_path` (with `is_dir` indicating whether `rel_path` itself is a directory) against
/// a positive form of an exclusion pattern (`!glob`).
///
/// Mirrors `oms_platform_fs_safe::walk_confined` `ExcludeRule` semantics:
/// - Trailing `/` marks the rule directory-only: non-directory leaf entries matching the pattern
///   are preserved, while matching directories and any descendants beneath a matching ancestor
///   directory are excluded.
/// - Patterns without a leading or interior `/` (such as `target`, `foo/`, or `*.bak`) match
///   individual path segments: any matching ancestor directory segment excludes the entry, and
///   the final segment excludes the entry unless the rule is directory-only and `!is_dir`.
/// - Anchored patterns (leading `/`) and patterns containing `/` match against full relative
///   paths: any matching ancestor directory prefix excludes the entry, and the full path excludes
///   the entry unless the rule is directory-only and `!is_dir`.
fn matches_exclude_pattern(pattern: &str, rel_path: &str, is_dir: bool) -> bool {
    let shape = parse_exclude_shape(pattern);
    if shape.core.is_empty() {
        return false;
    }
    if !shape.anchored && !shape.core.contains('/') {
        let mut segments = rel_path.split('/').peekable();
        while let Some(segment) = segments.next() {
            let is_final = segments.peek().is_none();
            if is_final && shape.dir_only && !is_dir {
                continue;
            }
            if glob_match(shape.core, segment) {
                return true;
            }
        }
        return false;
    }

    if rel_path
        .match_indices('/')
        .filter_map(|(end, _)| rel_path.get(..end))
        .any(|ancestor| glob_match(shape.core, ancestor))
    {
        return true;
    }
    if shape.dir_only && !is_dir {
        return false;
    }
    glob_match(shape.core, rel_path)
}

/// Returns `true` when any slash-separated segment of `rel_path` is a dotfile or hidden directory
/// (starting with `.` and longer than one byte, excluding `"."`).
pub(crate) fn has_hidden_component(rel_path: &str) -> bool {
    rel_path
        .split('/')
        .any(|segment| segment.starts_with('.') && segment.len() > 1)
}

/// Escape glob metacharacters in a literal path so `**/{escaped}` performs a literal suffix match.
pub(crate) fn escape_glob_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if matches!(ch, '*' | '?' | '[' | ']' | '{' | '}' | '\\') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

/// Build anchored sibling exclusion rules along every ancestor prefix of a non-empty `scope_dir`,
/// preventing unnecessary traversal of unrelated sibling trees.
pub(crate) fn ancestor_sibling_exclusions(
    safe_dir: &SafeDir,
    scope_dir: &RelativeResourcePath,
) -> Vec<String> {
    if scope_dir.is_root() {
        return Vec::new();
    }
    let mut exclusions = Vec::new();
    let mut parent_rel = String::new();
    let mut escaped_parent = String::new();
    for segment in scope_dir.segments() {
        let remaining = MAX_TOP_LEVEL_SIBLING_EXCLUSIONS.saturating_sub(exclusions.len());
        if remaining == 0 {
            break;
        }
        if let Ok(entries) = safe_dir.list_dir_bounded(&parent_rel, remaining) {
            for entry in entries {
                if entry.name == segment {
                    continue;
                }
                let escaped_name = escape_glob_literal(&entry.name);
                if escaped_parent.is_empty() {
                    exclusions.push(format!("/{escaped_name}"));
                } else {
                    exclusions.push(format!("/{escaped_parent}/{escaped_name}"));
                }
            }
        }
        let escaped_seg = escape_glob_literal(segment);
        if parent_rel.is_empty() {
            parent_rel.push_str(segment);
            escaped_parent.push_str(&escaped_seg);
        } else {
            parent_rel.push('/');
            parent_rel.push_str(segment);
            escaped_parent.push('/');
            escaped_parent.push_str(&escaped_seg);
        }
    }
    exclusions
}

/// Parameters controlling a broker-authorized confined recursive directory walk.
pub(crate) struct AuthorizedWalkParams<'params> {
    pub(crate) root_handle: &'params ResourceHandleId,
    pub(crate) scope_dir: &'params RelativeResourcePath,
    pub(crate) exclude_patterns: &'params [String],
    pub(crate) include_hidden: bool,
    pub(crate) respect_gitignore: bool,
    pub(crate) max_entries: usize,
    pub(crate) max_depth_below_scope: Option<usize>,
    pub(crate) epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
}

/// Perform a confined recursive walk of `safe_dir` beneath `params.scope_dir` using iterative
/// deepening so EVERY visited subdirectory at EVERY depth is authorized via
/// [`oms_sdk::HostCapProxy::fs_list`] BEFORE `SafeDir` opens it and BEFORE any pattern or
/// file-type filtering runs (`R13`, `B3`, `CS-34`).
///
/// Precondition: the caller has already authorized `params.scope_dir` itself via
/// `ctx.host_caps.fs_list`.
pub(crate) async fn walk_confined_authorized(
    ctx: &ToolExecutionContext,
    safe_dir: &SafeDir,
    params: &AuthorizedWalkParams<'_>,
) -> Result<WalkReport, SdkError> {
    let mut exclude_patterns = ancestor_sibling_exclusions(safe_dir, params.scope_dir);
    exclude_patterns.extend(params.exclude_patterns.iter().cloned());

    let scope_depth = if params.scope_dir.is_root() {
        0
    } else {
        params.scope_dir.segments().count()
    };
    let target_max_depth = match params.max_depth_below_scope {
        Some(rel_depth) => scope_depth
            .saturating_add(rel_depth)
            .min(DEFAULT_WALK_MAX_DEPTH),
        None => DEFAULT_WALK_MAX_DEPTH,
    };
    let mut current_max_depth = scope_depth.saturating_add(1).min(target_max_depth);

    let mut authorized_dirs: BTreeSet<String> = BTreeSet::new();
    authorized_dirs.insert(params.scope_dir.as_str().to_owned());

    loop {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled("confined walk cancelled".into()));
        }

        let config = WalkConfig {
            max_depth: current_max_depth,
            max_entries: params.max_entries,
            follow_symlinks: false,
            include_hidden: params.include_hidden,
            exclude_patterns: exclude_patterns.clone(),
            respect_gitignore_names: params.respect_gitignore,
        };
        let mut report = walk_confined(safe_dir, &config).map_err(map_fs_safe_error)?;

        let mut required_dirs: BTreeSet<String> = BTreeSet::new();
        let mut frontier_dirs: BTreeSet<String> = BTreeSet::new();

        for entry in &report.entries {
            let Some(rel_under_scope) = strip_scope_prefix(params.scope_dir, &entry.rel_path)
            else {
                continue;
            };
            collect_ancestor_dirs(
                params.scope_dir,
                rel_under_scope,
                &authorized_dirs,
                &mut required_dirs,
            );
            if entry.file_type == EntryKind::Directory {
                let entry_depth = entry.rel_path.split('/').count();
                if entry_depth >= current_max_depth {
                    frontier_dirs.insert(entry.rel_path.clone());
                } else if !authorized_dirs.contains(&entry.rel_path) {
                    required_dirs.insert(entry.rel_path.clone());
                }
            }
        }

        // Verify any concurrently created interior/ancestor directory before accepting `report`.
        authorize_dir_batch(
            ctx,
            params.root_handle,
            &required_dirs,
            &mut authorized_dirs,
            params.epochs,
        )
        .await?;

        let can_descend_further = current_max_depth < target_max_depth
            && report.limit_reason == Some(WalkLimitReason::MaxDepth)
            && !frontier_dirs.is_empty();

        if !can_descend_further {
            if report.limit_reason == Some(WalkLimitReason::MaxDepth)
                && frontier_dirs.is_empty()
                && scope_depth < target_max_depth
            {
                report.truncated = false;
                report.limit_reason = None;
            }
            return Ok(report);
        }

        // Authorize EVERY frontier directory via `ctx.host_caps.fs_list` BEFORE opening any of
        // them at the next depth; every error (including `NotFound` and `CapabilityDenied`) fails
        // closed.
        authorize_dir_batch(
            ctx,
            params.root_handle,
            &frontier_dirs,
            &mut authorized_dirs,
            params.epochs,
        )
        .await?;

        current_max_depth = current_max_depth.saturating_add(1);
    }
}

fn collect_ancestor_dirs(
    scope_dir: &RelativeResourcePath,
    rel_under_scope: &str,
    authorized_dirs: &BTreeSet<String>,
    out_required: &mut BTreeSet<String>,
) {
    let mut cursor = rel_under_scope;
    while let Some((parent, _)) = cursor.rsplit_once('/') {
        let full_parent = if scope_dir.is_root() {
            parent.to_owned()
        } else {
            format!("{}/{parent}", scope_dir.as_str())
        };
        if !authorized_dirs.contains(&full_parent) {
            out_required.insert(full_parent);
        }
        cursor = parent;
    }
}

async fn authorize_dir_batch(
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    dirs: &BTreeSet<String>,
    authorized_dirs: &mut BTreeSet<String>,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<(), SdkError> {
    for dir_str in dirs {
        if authorized_dirs.contains(dir_str) {
            continue;
        }
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled("confined walk cancelled".into()));
        }
        let rel_path = RelativeResourcePath::parse(dir_str).map_err(|err| {
            SdkError::CapabilityDenied(format!(
                "cannot authorize confined directory `{dir_str}`: {err}"
            ))
        })?;
        ctx.host_caps
            .fs_list(HostFsListRequest {
                root_handle: root_handle.clone(),
                relative_path: rel_path,
                max_entries: 1,
                lease_epoch: epochs.0,
                policy_epoch: epochs.1,
                capability_epoch: epochs.2,
            })
            .await?;
        authorized_dirs.insert(dir_str.clone());
    }
    Ok(())
}
/// Strip `scope_dir` prefix from `entry_rel_path`, returning the path relative to `scope_dir`.
pub(crate) fn strip_scope_prefix<'path>(
    scope_dir: &RelativeResourcePath,
    entry_rel_path: &'path str,
) -> Option<&'path str> {
    if scope_dir.is_root() {
        return Some(entry_rel_path);
    }
    let prefix = scope_dir.as_str();
    entry_rel_path
        .strip_prefix(prefix)
        .and_then(|rest| rest.strip_prefix('/'))
}
