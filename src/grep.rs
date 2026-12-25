//! The strictly brokered `grep` tool: pure-Rust regex content search over
//! [`oms_sdk::HostCapProxy::fs_grep`] (`CS-19`).
//!
//! Supports `pattern`, `path` (with optional inline line-range selectors), `glob` / `!glob`
//! exclusions, `.gitignore` with zero-hit notes, `context_lines`, per-file match cap,
//! `offset`/`limit` pagination, hashline output formatting (`N:xxxx|...`), and an optional
//! read-provenance recorder callback so downstream edit tools know which complete lines were
//! observed.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
    sync::Arc,
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ConflictFootprint, ContentBlock, FsConstraints, MountMode,
    RelativeResourcePath, ResourceHandleId, SchedulingClass, SpeculationClass, ToolDescriptor,
    ToolInvocation, ToolOutput,
};
use oms_sdk::{
    EpochSnapshot, HostFsGrepRequest, SdkError, Tool, ToolExecutionContext,
    fs_grant::authorize_fs_grep,
};
use serde::Deserialize;

use crate::{
    DEFAULT_ROOT_HANDLE, format_skipped_entries_note,
    glob_filter::GlobFilterSet,
    granted_read::GrantedReader,
    grep_scan::{
        RawMatch, fetch_full_utf8_via_broker, format_grep_row, parse_grep_path_target,
        process_broker_grep_response, truncate_grep_line, validate_grep_pattern,
    },
    hashline::{compute_hashline_tag, format_hashline_header},
    read_selector::is_line_in_ranges,
    resolve_root_handle, workspace_read,
};

/// Default maximum total matches returned per `grep` page when `limit` is omitted.
pub const DEFAULT_GREP_LIMIT: u32 = 100;

/// Hard upper bound on total matches returned in a single `grep` page (`CS-37`).
pub const MAX_GREP_LIMIT_CAP: u32 = 500;

/// Default per-file match cap when searching directories / multiple files.
pub const DEFAULT_MULTI_FILE_MATCH_CAP: u32 = 10;

/// Default per-file match cap when targeting a single file.
pub const DEFAULT_SINGLE_FILE_MATCH_CAP: u32 = 50;

/// Hard upper bound on per-file match cap (`CS-37`).
pub const MAX_PER_FILE_MATCH_CAP: u32 = 200;

/// Maximum context lines before and after each match (`CS-37`).
pub const MAX_GREP_CONTEXT_LINES: u32 = 20;

/// Maximum file size scanned by `grep` per regular file (1 MiB, matching the broker ceiling,
/// `CS-37`).
pub const MAX_GREP_FILE_BYTES: usize = 1024 * 1024;

/// Maximum UTF-8 bytes stored or rendered for any single grep match or context line (`CS-37`).
pub const MAX_GREP_LINE_BYTES: usize = 2_048;

/// Maximum UTF-8 bytes emitted in grep `content_blocks` text (and mirrored cap for `details_json`
/// match rows) per invocation (`CS-37`).
pub const MAX_GREP_OUTPUT_BYTES: usize = 256 * 1024;

/// Maximum cumulative file bytes loaded on demand across a single `grep` invocation for context
/// lines or read-provenance recording (`CS-37`).
pub const MAX_GREP_TOTAL_FILE_TEXT_BYTES: usize = 16 * 1024 * 1024;

/// Internal broker match fetch ceiling before per-file capping and pagination (`CS-37`).
const BROKER_GREP_FETCH_CAP: u32 = 2000;

/// Complete LF-normalized file snapshot and matching content tag loaded for a grepped file (`CS-83`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrepFileSnapshot {
    /// Full LF-normalized file text for content-tag verification.
    pub file_text: String,
    /// Whole-file 4-hex XXH32 content tag computed from `file_text`.
    pub file_hash: String,
}

/// Provenance record emitted by [`GrepTool`] for each file rendered in a search response so
/// subsequent edit tools know which complete lines and content snapshot were already seen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrepProvenanceRecord {
    /// Root handle under which the file was searched.
    pub root_handle: ResourceHandleId,
    /// Validated relative path of the matched file.
    pub relative_path: RelativeResourcePath,
    /// Complete LF-normalized file text and matching whole-file content tag when loaded.
    pub snapshot: Option<GrepFileSnapshot>,
    /// Sorted, deduplicated 1-based line numbers shown completely to the model (truncated lines
    /// are excluded so edit tools never accept replacements on partially seen lines).
    pub seen_lines: Vec<u32>,
}

/// Optional callback invoked by [`GrepTool`] for each file whose lines are shown in a search
/// result, recording read provenance for subsequent edits.
pub type GrepProvenanceRecorder = Arc<dyn Fn(&GrepProvenanceRecord) + Send + Sync>;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GrepInput {
    #[serde(default)]
    root_handle: Option<String>,
    pattern: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    glob: Option<String>,
    #[serde(default)]
    globs: Option<Vec<String>>,
    #[serde(default)]
    exclude: Option<Vec<String>>,
    #[serde(default)]
    regex: Option<bool>,
    #[serde(default)]
    case_insensitive: Option<bool>,
    #[serde(default)]
    context_lines: Option<u32>,
    #[serde(default)]
    max_matches_per_file: Option<u32>,
    #[serde(default)]
    offset: Option<u32>,
    #[serde(default)]
    limit: Option<u32>,
    #[serde(default)]
    hashline: Option<bool>,
}

struct DisplayRow {
    is_match: bool,
    line_text: String,
    line_truncated: bool,
}

/// Strictly brokered regex search tool (`grep`).
#[derive(Clone, Default)]
pub struct GrepTool {
    provenance_recorder: Option<GrepProvenanceRecorder>,
    default_hashline: bool,
}

impl std::fmt::Debug for GrepTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GrepTool")
            .field(
                "has_provenance_recorder",
                &self.provenance_recorder.is_some(),
            )
            .field("default_hashline", &self.default_hashline)
            .finish()
    }
}

impl GrepTool {
    /// Create a brokered [`GrepTool`] with hashline (`N:xxxx|...`) formatting enabled by default.
    pub fn new() -> Self {
        Self {
            provenance_recorder: None,
            default_hashline: true,
        }
    }

    /// Configure whether hashline output (`N:xxxx|...`) is enabled when callers omit `hashline`.
    pub const fn with_default_hashline(mut self, enabled: bool) -> Self {
        self.default_hashline = enabled;
        self
    }

    /// Attach a [`GrepProvenanceRecorder`] invoked for each file surfaced in `grep` output.
    pub fn with_provenance_recorder(mut self, recorder: GrepProvenanceRecorder) -> Self {
        self.provenance_recorder = Some(recorder);
        self
    }
}

/// Whether `text` still has the text of each match on the line of the match.
fn still_has_matches(text: &str, hits: &[RawMatch]) -> bool {
    let lines: Vec<&str> = text.lines().collect();
    hits.iter().all(|hit| {
        // The broker keeps a byte order mark, and cuts a part out of a long line.
        let found = hit.line_text.trim_start_matches('\u{FEFF}');
        let line = lines.get(hit.line_number.saturating_sub(1) as usize);
        line.is_some_and(|line| *line == found || (hit.line_truncated && line.contains(found)))
    })
}

#[async_trait]
impl Tool for GrepTool {
    #[expect(
        clippy::expect_used,
        reason = "DEFAULT_ROOT_HANDLE is a constant valid handle id"
    )]
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: "grep".to_owned(),
            description: "Search UTF-8 workspace files with pure-Rust regex via the OMS Host Capability Broker (`HostCapProxy::fs_grep`). Supports `glob` / `!glob` exclusions, context lines, per-file caps, pagination, line-range selectors (`path.rs:10-50`), and hashline (`N:xxxx|...`) formatting. Respects `.gitignore` rules and skips hidden files during directory walks."
                .to_owned(),
            input_schema_json: serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "root_handle": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Opaque host-authorized root directory handle (defaults to \"workspace\" when omitted)."
                    },
                    "pattern": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Regular expression (or literal substring when `regex: false`) to search for."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional relative file or directory path beneath root_handle; supports inline line-range selectors such as `src/lib.rs:10-50` or `src/lib.rs:10-20,40-50`."
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional glob or `;`-separated globs / `!glob` exclusions restricting searched paths."
                    },
                    "globs": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional array of include globs and `!glob` exclusions."
                    },
                    "exclude": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional array of exclusion globs (with or without leading `!`)."
                    },
                    "regex": {
                        "type": "boolean",
                        "description": "Interpret `pattern` as a Rust regular expression (defaults to true)."
                    },
                    "case_insensitive": {
                        "type": "boolean",
                        "description": "Perform case-insensitive matching (defaults to false)."
                    },
                    "context_lines": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_GREP_CONTEXT_LINES,
                        "description": "Number of context lines shown before and after each match (defaults to 0, capped at 20)."
                    },
                    "max_matches_per_file": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_PER_FILE_MATCH_CAP,
                        "description": "Maximum matches returned per file (defaults to 10 for directories, 50 for a single file)."
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Zero-based pagination offset into capped matches (defaults to 0)."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_GREP_LIMIT_CAP,
                        "description": "Maximum matches returned in this page (defaults to 100, capped at 500)."
                    },
                    "hashline": {
                        "type": "boolean",
                        "description": "Format output rows with `N:xxxx|...` hashline anchors (defaults to true)."
                    }
                },
                "required": ["pattern"]
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: Some(workspace_read()),
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![CapabilitySpec::FsRead {
                root_handle: ResourceHandleId::new(DEFAULT_ROOT_HANDLE)
                    .expect("static root handle must be valid"),
                subpath: None,
                constraints: FsConstraints {
                    max_read_bytes: Some(MAX_GREP_FILE_BYTES as u64),
                    allow_list_dir: true,
                    allow_subdirectories: true,
                    allowed_extensions: Vec::new(),
                },
            }],
        }
    }

    fn invocation_capabilities(
        &self,
        arguments: &serde_json::Value,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        let input: GrepInput = serde_json::from_value(arguments.clone()).map_err(|error| {
            SdkError::InvalidArgument(format!("invalid grep arguments: {error}"))
        })?;
        let root_handle = resolve_root_handle(input.root_handle)?;
        let (rel_path, _) = parse_grep_path_target(input.path.as_deref())?;
        Ok(vec![CapabilitySpec::FsRead {
            root_handle,
            subpath: (!rel_path.is_root()).then_some(rel_path),
            constraints: FsConstraints {
                max_read_bytes: Some(MAX_GREP_FILE_BYTES as u64),
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        }])
    }

    fn invocation_footprint(&self, arguments: &serde_json::Value) -> Option<ConflictFootprint> {
        let root_handle = arguments
            .get("root_handle")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let resolved = resolve_root_handle(root_handle).ok()?;
        Some(ConflictFootprint {
            read_resources: vec![resolved],
            ..ConflictFootprint::default()
        })
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "grep cancelled before execution".into(),
            ));
        }

        let input: GrepInput =
            serde_json::from_value(invocation.arguments_json.clone()).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid grep arguments: {error}"))
            })?;

        let root_handle = resolve_root_handle(input.root_handle)?;
        let (relative_path, line_ranges) = parse_grep_path_target(input.path.as_deref())?;
        let use_regex = input.regex.unwrap_or(true);
        let case_insensitive = input.case_insensitive.unwrap_or(false);
        validate_grep_pattern(&input.pattern)?;

        let filter_set = GlobFilterSet::parse(
            input.glob.as_deref(),
            input.globs.as_deref(),
            input.exclude.as_deref(),
        )?;
        let context_lines = input.context_lines.unwrap_or(0).min(MAX_GREP_CONTEXT_LINES);
        let offset = input.offset.unwrap_or(0) as usize;
        let limit = match input.limit {
            None => DEFAULT_GREP_LIMIT as usize,
            Some(0) => {
                return Err(SdkError::InvalidArgument("grep limit must be >= 1".into()));
            }
            Some(val) => val.min(MAX_GREP_LIMIT_CAP) as usize,
        };
        if matches!(input.max_matches_per_file, Some(0)) {
            return Err(SdkError::InvalidArgument(
                "grep max_matches_per_file must be >= 1".into(),
            ));
        }
        let use_hashline = input.hashline.unwrap_or(self.default_hashline);

        // Fail closed (`CS-34`): require an explicit matching grep grant; empty grants never bypass.
        if !authorize_fs_grep(
            &invocation.granted_capabilities,
            &root_handle,
            &relative_path,
            Some(MAX_GREP_FILE_BYTES as u64),
        ) {
            return Err(SdkError::CapabilityDenied(format!(
                "grep under `{}` on root `{root_handle}` denied by granted capabilities",
                relative_path.as_str()
            )));
        }

        let epochs = EpochSnapshot::from_invocation(&invocation);
        let scope_display = if relative_path.is_root() {
            "."
        } else {
            relative_path.as_str()
        };

        ctx.progress
            .emit(
                format!("searching `{scope_display}` with pattern"),
                None,
                None,
            )
            .await?;

        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled("grep cancelled before search".into()));
        }

        let resp = ctx
            .host_caps
            .fs_grep(HostFsGrepRequest {
                root_handle: root_handle.clone(),
                relative_path: relative_path.clone(),
                pattern: input.pattern.clone(),
                regex: use_regex,
                case_insensitive,
                path_glob: filter_set.broker_grep_path_glob(),
                max_matches: BROKER_GREP_FETCH_CAP,
                max_file_bytes: Some(MAX_GREP_FILE_BYTES as u64),
                lease_epoch: epochs.lease_epoch,
                policy_epoch: epochs.policy_epoch,
                capability_epoch: epochs.capability_epoch,
            })
            .await?;

        let reader = GrantedReader {
            ctx: &ctx,
            root_handle: &root_handle,
            granted_capabilities: &invocation.granted_capabilities,
            epochs,
        };
        let collection = process_broker_grep_response(
            resp,
            &reader,
            &relative_path,
            &filter_set,
            line_ranges.as_deref(),
        )
        .await?;

        let default_per_file = if collection.is_single_file_target {
            DEFAULT_SINGLE_FILE_MATCH_CAP
        } else {
            DEFAULT_MULTI_FILE_MATCH_CAP
        };
        let per_file_cap = input
            .max_matches_per_file
            .unwrap_or(default_per_file)
            .min(MAX_PER_FILE_MATCH_CAP) as usize;

        // Apply per-file match cap while preserving deterministic file/line order.
        let mut per_file_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut capped_files: BTreeSet<String> = BTreeSet::new();
        let mut capped_matches: Vec<RawMatch> = Vec::new();

        for hit in collection.matches {
            let key = hit.relative_path.as_str().to_owned();
            let count = per_file_counts.entry(key.clone()).or_insert(0);
            *count = count.saturating_add(1);
            if *count > per_file_cap {
                capped_files.insert(key);
                continue;
            }
            capped_matches.push(hit);
        }

        let total_capped_matches = capped_matches.len();
        let page_end = offset.saturating_add(limit).min(total_capped_matches);
        let page_matches: Vec<RawMatch> = if offset < total_capped_matches {
            capped_matches
                .get(offset..page_end)
                .map_or_default(<[RawMatch]>::to_vec)
        } else {
            Vec::new()
        };

        // Group page matches by file while preserving first-appearance file order.
        let mut file_order: Vec<RelativeResourcePath> = Vec::new();
        let mut grouped: BTreeMap<String, Vec<RawMatch>> = BTreeMap::new();
        for hit in page_matches {
            let key = hit.relative_path.as_str().to_owned();
            if !grouped.contains_key(&key) {
                file_order.push(hit.relative_path.clone());
            }
            grouped.entry(key).or_default().push(hit);
        }

        if file_order.is_empty() {
            ctx.progress
                .emit("matched 0 line(s) across 0 file(s)", Some(0), None)
                .await?;
            let mut msg_parts = Vec::new();
            if offset > 0 && total_capped_matches > 0 {
                msg_parts.push(format!(
                    "No more matches (offset {offset} is past {total_capped_matches} total match(es))."
                ));
                if collection.backend_truncated {
                    msg_parts.push(
                        "[Search truncated at backend match limit; narrow `path`, `glob`, or `pattern`]"
                            .to_owned(),
                    );
                }
            } else if collection.backend_truncated {
                msg_parts.push(
                    "No matches remained after local filtering, but the broker search stopped early at its match limit; matching lines may exist beyond the scan limit. Narrow `path`, `glob`, or `pattern`."
                        .to_owned(),
                );
            } else {
                msg_parts.push("No matches found.".to_owned());
            }
            if collection.skipped_entries > 0 {
                msg_parts.push(format_skipped_entries_note(collection.skipped_entries));
            }
            if let Some(ref hint) = collection.gitignore_hint {
                msg_parts.push(hint.clone());
            }
            let mut details_json = serde_json::json!({
                "path": relative_path.as_str(),
                "pattern": input.pattern,
                "match_count": 0,
                "total_matches": total_capped_matches,
                "file_count": 0,
                "files_scanned": collection.files_scanned,
                "skipped_entries": collection.skipped_entries,
                "offset": offset,
                "limit": limit,
                "truncated": collection.backend_truncated || !capped_files.is_empty(),
                "line_truncated": false,
                "has_more": collection.backend_truncated,
                "hashline": use_hashline,
                "matches": [],
            });
            if let (Some(hint), Some(map)) =
                (collection.gitignore_hint, details_json.as_object_mut())
            {
                map.insert(
                    "gitignore_fallback_hint".to_owned(),
                    serde_json::Value::String(hint),
                );
            }
            return Ok(ToolOutput {
                content_blocks: vec![ContentBlock::Text {
                    text: msg_parts.join("\n"),
                }],
                details_json,
                is_error: false,
                artifacts: Vec::new(),
            });
        }

        let need_file_text = context_lines > 0 || self.provenance_recorder.is_some();
        let mut loaded_file_text_bytes: usize = 0;
        let mut rendered_text_bytes: usize = 0;
        let mut rendered_json_bytes: usize = 0;
        let mut rendered_match_count: usize = 0;
        let mut output_byte_capped = false;
        let mut any_line_truncated = false;

        let mut output_sections = Vec::with_capacity(file_order.len());
        let mut matches_json = Vec::new();
        let mut provenance = Vec::new();

        for rel_path in &file_order {
            if output_byte_capped {
                break;
            }
            let rel_str = rel_path.as_str();
            let Some(file_hits) = grouped.get(rel_str) else {
                continue;
            };

            // Load at most ONE file at a time on demand strictly through `ctx.host_caps.fs_read`
            // within the cumulative byte budget (`CS-37`) so broker `max_read_bytes` limits and
            // fencing epochs are always enforced on the second read.
            let full_text: Option<String> = if need_file_text {
                let remaining_budget =
                    MAX_GREP_TOTAL_FILE_TEXT_BYTES.saturating_sub(loaded_file_text_bytes);
                let per_file_cap_bytes = MAX_GREP_FILE_BYTES.min(remaining_budget);
                let (loaded, bytes_read) = if per_file_cap_bytes == 0 {
                    (None, 0)
                } else {
                    fetch_full_utf8_via_broker(&reader, rel_path, per_file_cap_bytes).await?
                };
                loaded_file_text_bytes = loaded_file_text_bytes.saturating_add(bytes_read);

                // The file can change after the search. Then show the lines that the broker found,
                // without a tag for the new text.
                loaded.filter(|text| still_has_matches(text, file_hits))
            } else {
                None
            };

            let file_hash = full_text.as_deref().map(compute_hashline_tag);
            let file_lines: Option<Vec<&str>> =
                full_text.as_deref().map(|text| text.lines().collect());
            let header = match file_hash {
                Some(ref tag) => format_hashline_header(rel_str, tag),
                None => format!("[{rel_str}]"),
            };
            let section_sep_bytes = if output_sections.is_empty() { 0 } else { 2 };

            let mut display_rows: BTreeMap<u32, DisplayRow> = BTreeMap::new();
            let mut file_accepted_hits: usize = 0;
            let mut pending_text_bytes = rendered_text_bytes
                .saturating_add(section_sep_bytes)
                .saturating_add(header.len());

            for hit in file_hits {
                let mut candidate_rows: Vec<(u32, DisplayRow)> = Vec::new();
                if let Some(ref lines) = file_lines {
                    let start_ctx = hit.line_number.saturating_sub(context_lines).max(1);
                    let total_u32 = u32::try_from(lines.len()).unwrap_or(u32::MAX);
                    let end_ctx = hit.line_number.saturating_add(context_lines).min(total_u32);
                    for line_no in start_ctx..=end_ctx {
                        if let Some(ref ranges) = line_ranges {
                            if !is_line_in_ranges(line_no, ranges) {
                                continue;
                            }
                        }
                        let is_match = line_no == hit.line_number;
                        let line_idx = line_no.saturating_sub(1) as usize;
                        if let Some(&src_line) = lines.get(line_idx) {
                            let (line_text, line_truncated) = truncate_grep_line(src_line);
                            candidate_rows.push((
                                line_no,
                                DisplayRow {
                                    is_match,
                                    line_text,
                                    line_truncated,
                                },
                            ));
                        }
                    }
                } else {
                    candidate_rows.push((
                        hit.line_number,
                        DisplayRow {
                            is_match: true,
                            line_text: hit.line_text.clone(),
                            line_truncated: hit.line_truncated,
                        },
                    ));
                }

                let added_text_bytes: usize = candidate_rows
                    .iter()
                    .filter(|(line_no, _)| !display_rows.contains_key(line_no))
                    .map(|(line_no, row)| {
                        format_grep_row(
                            use_hashline,
                            *line_no,
                            true,
                            &row.line_text,
                            row.line_truncated,
                        )
                        .len()
                        .saturating_add(5)
                    })
                    .sum();
                let hit_truncated = candidate_rows
                    .iter()
                    .find(|(line_no, _)| *line_no == hit.line_number)
                    .map_or(hit.line_truncated, |(_, row)| row.line_truncated);

                let mut match_obj = serde_json::json!({
                    "path": rel_str,
                    "line_number": hit.line_number,
                    "line_text": hit.line_text,
                    "line_truncated": hit_truncated,
                });
                if let (Some(col), Some(map)) = (hit.column, match_obj.as_object_mut()) {
                    map.insert("column".to_owned(), serde_json::Value::Number(col.into()));
                }
                // Escapes can make the JSON much larger than the line. One byte is for the comma.
                let added_json_bytes = match_obj.to_string().len().saturating_add(1);

                if pending_text_bytes.saturating_add(added_text_bytes) > MAX_GREP_OUTPUT_BYTES
                    || rendered_json_bytes.saturating_add(added_json_bytes) > MAX_GREP_OUTPUT_BYTES
                {
                    output_byte_capped = true;
                    break;
                }

                pending_text_bytes = pending_text_bytes.saturating_add(added_text_bytes);
                rendered_json_bytes = rendered_json_bytes.saturating_add(added_json_bytes);
                file_accepted_hits = file_accepted_hits.saturating_add(1);
                rendered_match_count = rendered_match_count.saturating_add(1);
                matches_json.push(match_obj);

                for (line_no, row) in candidate_rows {
                    display_rows
                        .entry(line_no)
                        .and_modify(|existing| {
                            if row.is_match {
                                existing.is_match = true;
                            }
                            existing.line_truncated |= row.line_truncated;
                        })
                        .or_insert(row);
                }
            }

            if file_accepted_hits == 0 {
                break;
            }

            let mut section_lines = Vec::with_capacity(display_rows.len().saturating_add(2));
            section_lines.push(header);
            let mut prev_line: Option<u32> = None;
            let mut seen_lines = Vec::with_capacity(display_rows.len());
            for (line_no, row) in display_rows {
                if prev_line.is_some_and(|prev| line_no > prev.saturating_add(1)) {
                    section_lines.push("...".to_owned());
                }
                section_lines.push(format_grep_row(
                    use_hashline,
                    line_no,
                    row.is_match,
                    &row.line_text,
                    row.line_truncated,
                ));
                if row.line_truncated {
                    any_line_truncated = true;
                } else {
                    // Record only completely displayed lines in provenance so edit tools never
                    // overwrite lines whose tail the model did not see.
                    seen_lines.push(line_no);
                }
                prev_line = Some(line_no);
            }

            if capped_files.contains(rel_str) {
                section_lines.push(format!(
                    "… (per-file match cap of {per_file_cap} reached for `{rel_str}`)"
                ));
            }
            let section_text = section_lines.join("\n");
            rendered_text_bytes = rendered_text_bytes
                .saturating_add(section_sep_bytes)
                .saturating_add(section_text.len());
            output_sections.push(section_text);

            if self.provenance_recorder.is_some() {
                let snapshot =
                    full_text
                        .zip(file_hash)
                        .map(|(file_text, file_hash)| GrepFileSnapshot {
                            file_text,
                            file_hash,
                        });
                provenance.push(GrepProvenanceRecord {
                    root_handle: root_handle.clone(),
                    relative_path: rel_path.clone(),
                    snapshot,
                    seen_lines,
                });
            }
        }

        let rendered_file_count = output_sections.len();
        let actual_page_end = offset.saturating_add(rendered_match_count);
        let has_more = actual_page_end < total_capped_matches
            || collection.backend_truncated
            || output_byte_capped;
        let next_offset = (actual_page_end < total_capped_matches).then_some(actual_page_end);

        ctx.progress
            .emit(
                format!(
                    "matched {rendered_match_count} line(s) across {rendered_file_count} file(s)"
                ),
                Some(rendered_match_count as u64),
                None,
            )
            .await?;

        // Nothing can fail from here on, so the caller does get the lines that are recorded.
        if let Some(recorder) = &self.provenance_recorder {
            for record in &provenance {
                recorder(record);
            }
        }

        let mut text = output_sections.join("\n\n");
        if has_more {
            if let Some(next) = next_offset {
                let prefix = if output_byte_capped {
                    "Output truncated at byte limit; showing"
                } else {
                    "Showing"
                };
                #[expect(
                    clippy::let_underscore_must_use,
                    reason = "writing into a String is infallible"
                )]
                let _ = write!(
                    text,
                    "\n\n[{prefix} matches {}-{} of {}; pass `offset: {next}` for more]",
                    offset.saturating_add(1),
                    actual_page_end,
                    total_capped_matches
                );
            } else {
                text.push_str("\n\n[Search truncated at backend match limit; narrow `path`, `glob`, or `pattern`]");
            }
        }
        if collection.skipped_entries > 0 {
            text.push_str("\n\n");
            text.push_str(&format_skipped_entries_note(collection.skipped_entries));
        }

        let truncated = has_more || !capped_files.is_empty() || any_line_truncated;
        let capped_file_list: Vec<String> = capped_files.into_iter().collect();
        let mut details_json = serde_json::json!({
            "path": relative_path.as_str(),
            "pattern": input.pattern,
            "match_count": rendered_match_count,
            "total_matches": total_capped_matches,
            "file_count": rendered_file_count,
            "files_scanned": collection.files_scanned,
            "skipped_entries": collection.skipped_entries,
            "offset": offset,
            "limit": limit,
            "max_matches_per_file": per_file_cap,
            "context_lines": context_lines,
            "hashline": use_hashline,
            "truncated": truncated,
            "line_truncated": any_line_truncated,
            "output_truncated": output_byte_capped,
            "has_more": has_more,
            "capped_files": capped_file_list,
            "matches": matches_json,
        });
        if let (Some(next), Some(map)) = (next_offset, details_json.as_object_mut()) {
            map.insert(
                "next_offset".to_owned(),
                serde_json::Value::Number(next.into()),
            );
        }

        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}
