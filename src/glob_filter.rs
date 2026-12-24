//! Shared glob inclusion/exclusion pattern parsing, validation, and confined-walk scoping
//! for `glob` and `grep`.

use oms_contracts::RelativeResourcePath;
use oms_platform_fs_safe::{SafeDir, glob_match};
use oms_sdk::SdkError;

/// Maximum UTF-8 byte length accepted for a single glob pattern (`CS-37`).
pub const MAX_GLOB_PATTERN_BYTES: usize = 4096;

/// Maximum number of glob / exclusion patterns accepted in one tool invocation (`CS-37`).
pub const MAX_GLOB_PATTERNS_COUNT: usize = 64;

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
    /// Parse raw glob strings (supporting `;`-delimited or `,`-delimited lists outside `{...}`
    /// braces, plus leading `!` exclusions) and validate every pattern fail-closed.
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

    /// Returns `true` when `rel_path` matches at least one include pattern (or `includes` is empty)
    /// and does NOT match any exclusion pattern.
    pub fn matches(&self, rel_path: &str) -> bool {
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
            .any(|pattern| matches_exclude_pattern(pattern, rel_path))
    }

    /// Convert exclusions into `oms_platform_fs_safe::WalkConfig::exclude_patterns` format
    /// (positive exclude rules without leading `!`).
    pub fn walk_exclude_patterns(&self) -> Vec<String> {
        self.excludes.clone()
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

/// Split `;`-separated glob patterns without splitting inside `{a,b}` brace groups.
fn split_glob_tokens(input: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut brace_depth: usize = 0;
    let mut start: usize = 0;
    let mut escaped = false;

    for (idx, ch) in input.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' => escaped = true,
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

/// Validate glob syntax and byte bounds fail-closed (`CS-34`, `CS-37`).
pub(crate) fn validate_glob_pattern(pattern: &str) -> Result<(), SdkError> {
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

    // Verify balanced brackets/braces and no trailing escape.
    let mut chars = pattern.chars().peekable();
    let mut brace_depth: usize = 0;
    let mut in_class = false;
    let mut class_first = false;

    while let Some(ch) = chars.next() {
        if ch == '\\' {
            if chars.next().is_none() {
                return Err(SdkError::InvalidArgument(format!(
                    "malformed glob pattern `{pattern}`: trailing backslash"
                )));
            }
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
                if matches!(chars.peek(), Some('!' | '^')) {
                    let _ = chars.next();
                }
            }
            '{' => {
                brace_depth = brace_depth.saturating_add(1);
                if brace_depth > 16 {
                    return Err(SdkError::InvalidArgument(format!(
                        "malformed glob pattern `{pattern}`: brace nesting exceeds limit"
                    )));
                }
            }
            '}' => {
                let Some(next_depth) = brace_depth.checked_sub(1) else {
                    return Err(SdkError::InvalidArgument(format!(
                        "malformed glob pattern `{pattern}`: unmatched `}}`"
                    )));
                };
                brace_depth = next_depth;
            }
            _ => {}
        }
    }

    if in_class {
        return Err(SdkError::InvalidArgument(format!(
            "malformed glob pattern `{pattern}`: unclosed `[`"
        )));
    }
    if brace_depth != 0 {
        return Err(SdkError::InvalidArgument(format!(
            "malformed glob pattern `{pattern}`: unclosed `{{`"
        )));
    }
    Ok(())
}

/// Match `rel_path` against a positive include glob `pattern`.
///
/// Patterns without `/` (such as `*.rs` or `Cargo.toml`) match at any depth (equivalent to
/// matching either the full path or the basename), while patterns containing `/` match against
/// the full relative path (supporting `**`, `*`, `?`, `[abc]`, `{a,b}`).
fn matches_include_pattern(pattern: &str, rel_path: &str) -> bool {
    let trimmed = pattern
        .strip_prefix("./")
        .unwrap_or(pattern)
        .trim_end_matches('/');
    if trimmed.is_empty() {
        return false;
    }
    if !trimmed.contains('/') {
        let basename = rel_path.rsplit('/').next().unwrap_or(rel_path);
        return glob_match(trimmed, basename) || glob_match(trimmed, rel_path);
    }
    let normalized = trimmed.strip_prefix('/').unwrap_or(trimmed);
    glob_match(normalized, rel_path)
}

/// Match `rel_path` against a positive form of an exclusion pattern (`!glob`).
///
/// Patterns without `/` (such as `target` or `*.bak`) exclude any path whose basename OR any
/// ancestor directory segment matches. Patterns with `/` exclude exact matches and descendants
/// beneath a matched directory prefix.
fn matches_exclude_pattern(pattern: &str, rel_path: &str) -> bool {
    let trimmed = pattern
        .strip_prefix("./")
        .unwrap_or(pattern)
        .trim_end_matches('/');
    if trimmed.is_empty() {
        return false;
    }
    if !trimmed.contains('/') {
        return rel_path
            .split('/')
            .any(|segment| glob_match(trimmed, segment));
    }
    let normalized = trimmed.strip_prefix('/').unwrap_or(trimmed);
    if glob_match(normalized, rel_path) {
        return true;
    }
    rel_path
        .strip_prefix(normalized)
        .is_some_and(|prefix_rest| prefix_rest.starts_with('/'))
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

/// Build anchored top-level sibling exclusion rules when walking a confined `SafeDir` scoped
/// to a non-empty `scope_dir`, preventing unnecessary traversal of unrelated sibling trees.
pub(crate) fn top_level_sibling_exclusions(
    safe_dir: &SafeDir,
    scope_dir: &RelativeResourcePath,
) -> Vec<String> {
    if scope_dir.is_root() {
        return Vec::new();
    }
    let Some(first_segment) = scope_dir.segments().next() else {
        return Vec::new();
    };
    let Ok(entries) = safe_dir.list_dir_bounded("", MAX_TOP_LEVEL_SIBLING_EXCLUSIONS) else {
        return Vec::new();
    };
    entries
        .into_iter()
        .filter(|entry| entry.name != first_segment)
        .map(|entry| format!("/{}", escape_glob_literal(&entry.name)))
        .collect()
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
