//! The brokered `grep` tool: pure-Rust regex content search over [`oms_sdk::HostCapProxy::fs_grep`]
//! with optional confined local fallback via [`oms_platform_fs_safe::walk_confined`].
//!
//! Supports `pattern`, `path` (with optional inline line-range selectors), `glob` / `!glob`
//! exclusions, `.gitignore` with zero-hit fallback hint, `context_lines`, per-file match cap,
//! `offset`/`limit` pagination, hashline output formatting (`N:xxxx|...`), and an optional
//! read-provenance recorder callback so downstream edit tools know which lines were observed.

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
use oms_platform_fs_safe::SafeDir;
use oms_sdk::{HostFsGrepRequest, SdkError, Tool, ToolExecutionContext};
use serde::Deserialize;

use crate::{
    DEFAULT_ROOT_HANDLE, MAX_HASHLINE_FILE_BYTES, ReadFileObserver, extract_fencing_epochs,
    glob_filter::GlobFilterSet,
    grep_scan::{
        RawMatch, authorize_local_grep, compile_grep_regex, fetch_full_utf8_via_broker,
        format_grep_row, is_fs_grep_unsupported, parse_grep_path_target,
        process_broker_grep_response, read_local_utf8_bounded, run_local_confined_grep,
        truncate_grep_line, verify_local_grep_matches_via_broker,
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

/// Maximum file size scanned by `grep` per regular file (4 MiB, `CS-37`).
pub const MAX_GREP_FILE_BYTES: usize = MAX_HASHLINE_FILE_BYTES;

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

/// Fixed JSON serialization overhead estimate per match object in `details_json["matches"]`.
const MATCH_JSON_OVERHEAD_BYTES: usize = 80;

/// Provenance record emitted by [`GrepTool`] for each file rendered in a search response so
/// subsequent edit tools know which lines and content snapshot were already seen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrepProvenanceRecord {
    /// Root handle under which the file was searched.
    pub root_handle: ResourceHandleId,
    /// Validated relative path of the matched file.
    pub relative_path: RelativeResourcePath,
    /// Full LF-normalized file text when available, for content-tag verification.
    pub file_text: Option<String>,
    /// Whole-file 4-hex XXH32 content tag when `file_text` was loaded.
    pub file_hash: Option<String>,
    /// Sorted, deduplicated 1-based line numbers shown to the model (matches and context lines).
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
    #[serde(default, alias = "gitignore")]
    respect_gitignore: Option<bool>,
    #[serde(default, alias = "hidden")]
    include_hidden: Option<bool>,
    #[serde(default)]
    context_lines: Option<u32>,
    #[serde(default)]
    max_matches_per_file: Option<u32>,
    #[serde(default, alias = "skip")]
    offset: Option<u32>,
    #[serde(default)]
    limit: Option<u32>,
    #[serde(default)]
    hashline: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfinedRootMode {
    FallbackWhenUnsupported,
    Direct,
}

#[derive(Clone)]
struct RegisteredConfinedRoot {
    dir: Arc<SafeDir>,
    mode: ConfinedRootMode,
}

/// Brokered regex search tool (`grep`).
#[derive(Clone, Default)]
pub struct GrepTool {
    confined_roots: BTreeMap<ResourceHandleId, RegisteredConfinedRoot>,
    provenance_recorder: Option<GrepProvenanceRecorder>,
    read_observer: Option<ReadFileObserver>,
    default_hashline: bool,
}

impl std::fmt::Debug for GrepTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let handles: Vec<&str> = self
            .confined_roots
            .keys()
            .map(ResourceHandleId::as_str)
            .collect();
        formatter
            .debug_struct("GrepTool")
            .field("confined_roots", &handles)
            .field(
                "has_provenance_recorder",
                &self.provenance_recorder.is_some(),
            )
            .field("has_read_observer", &self.read_observer.is_some())
            .field("default_hashline", &self.default_hashline)
            .finish()
    }
}

impl GrepTool {
    /// Create a brokered [`GrepTool`] with hashline (`N:xxxx|...`) formatting enabled by default.
    pub fn new() -> Self {
        Self {
            confined_roots: BTreeMap::new(),
            provenance_recorder: None,
            read_observer: None,
            default_hashline: true,
        }
    }

    /// Configure whether hashline output (`N:xxxx|...`) is enabled when callers omit `hashline`.
    pub const fn with_default_hashline(mut self, enabled: bool) -> Self {
        self.default_hashline = enabled;
        self
    }

    /// Register a confined [`SafeDir`] for `root_handle` used strictly as a fallback when the
    /// active `HostCapProxy` does not implement `fs_grep`.
    pub fn with_confined_root(mut self, root_handle: ResourceHandleId, dir: Arc<SafeDir>) -> Self {
        self.confined_roots.insert(
            root_handle,
            RegisteredConfinedRoot {
                dir,
                mode: ConfinedRootMode::FallbackWhenUnsupported,
            },
        );
        self
    }

    /// Register a confined [`SafeDir`] for `root_handle` to search directly via `walk_confined`
    /// for in-process hosts.
    ///
    /// Execution still revalidates fencing epochs, `root_handle`, and broker read/list grants via
    /// [`oms_sdk::HostCapProxy`] before touching `dir`.
    pub fn with_direct_confined_root(
        mut self,
        root_handle: ResourceHandleId,
        dir: Arc<SafeDir>,
    ) -> Self {
        self.confined_roots.insert(
            root_handle,
            RegisteredConfinedRoot {
                dir,
                mode: ConfinedRootMode::Direct,
            },
        );
        self
    }

    /// Attach a [`GrepProvenanceRecorder`] invoked for each file surfaced in `grep` output.
    pub fn with_provenance_recorder(mut self, recorder: GrepProvenanceRecorder) -> Self {
        self.provenance_recorder = Some(recorder);
        self
    }

    /// Attach a [`ReadFileObserver`] notified with `(relative_path, full_lf_text, Some(&seen_lines))`
    /// whenever full file text is available for matched files.
    pub fn with_read_observer(mut self, observer: ReadFileObserver) -> Self {
        self.read_observer = Some(observer);
        self
    }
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
            description: "Search UTF-8 workspace files with pure-Rust regex via the OMS Host Capability Broker. Supports `glob` / `!glob` exclusions, `.gitignore` with zero-hit hints, context lines, per-file caps, pagination, line-range selectors (`path.rs:10-50`), and hashline (`N:xxxx|...`) formatting."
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
                    "respect_gitignore": {
                        "type": "boolean",
                        "description": "Honor `.gitignore` files and skip `.git` directories (defaults to true)."
                    },
                    "include_hidden": {
                        "type": "boolean",
                        "description": "Search dotfiles and hidden directories (defaults to false)."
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
        let compiled_regex = compile_grep_regex(&input.pattern, use_regex, case_insensitive)?;

        let filter_set = GlobFilterSet::parse(
            input.glob.as_deref(),
            input.globs.as_deref(),
            input.exclude.as_deref(),
        )?;
        let respect_gitignore = input.respect_gitignore.unwrap_or(true);
        let include_hidden = input.include_hidden.unwrap_or(false);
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

        let (lease_epoch, policy_epoch, capability_epoch) = extract_fencing_epochs(&invocation);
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

        let registered_local = self.confined_roots.get(&root_handle);
        let epochs = (lease_epoch, policy_epoch, capability_epoch);
        let collection = match registered_local {
            Some(local)
                if local.mode == ConfinedRootMode::Direct
                    || !respect_gitignore
                    || include_hidden =>
            {
                authorize_local_grep(&invocation, &ctx, &root_handle, &relative_path, epochs)
                    .await?;
                let mut local_collection = run_local_confined_grep(
                    &local.dir,
                    &relative_path,
                    &compiled_regex,
                    &filter_set,
                    line_ranges.as_deref(),
                    include_hidden,
                    respect_gitignore,
                )?;
                verify_local_grep_matches_via_broker(
                    &ctx,
                    &root_handle,
                    &mut local_collection,
                    epochs,
                )
                .await?;
                local_collection
            }
            maybe_local => {
                if !respect_gitignore || include_hidden {
                    let unsupported = match (!respect_gitignore, include_hidden) {
                        (true, true) => "`respect_gitignore: false` and `include_hidden: true`",
                        (true, false) => "`respect_gitignore: false`",
                        (false, true) => "`include_hidden: true`",
                        (false, false) => "",
                    };
                    return Err(SdkError::InvalidArgument(format!(
                        "grep {unsupported} is not supported in brokered-only mode because HostFsGrepRequest enforces `.gitignore` rules and excludes hidden files during directory walks; target a specific file via `path` or register a confined root"
                    )));
                }
                let broker_res = ctx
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
                        lease_epoch,
                        policy_epoch,
                        capability_epoch,
                    })
                    .await;

                match broker_res {
                    Ok(resp) => {
                        process_broker_grep_response(
                            resp,
                            &invocation,
                            &ctx,
                            &root_handle,
                            &relative_path,
                            &compiled_regex,
                            &filter_set,
                            line_ranges.as_deref(),
                            include_hidden,
                            respect_gitignore,
                            maybe_local.map(|local| local.dir.as_ref()),
                            epochs,
                        )
                        .await?
                    }
                    Err(err) if is_fs_grep_unsupported(&err) => {
                        if let Some(local) = maybe_local {
                            authorize_local_grep(
                                &invocation,
                                &ctx,
                                &root_handle,
                                &relative_path,
                                epochs,
                            )
                            .await?;
                            let mut local_collection = run_local_confined_grep(
                                &local.dir,
                                &relative_path,
                                &compiled_regex,
                                &filter_set,
                                line_ranges.as_deref(),
                                include_hidden,
                                respect_gitignore,
                            )?;
                            verify_local_grep_matches_via_broker(
                                &ctx,
                                &root_handle,
                                &mut local_collection,
                                epochs,
                            )
                            .await?;
                            local_collection
                        } else {
                            return Err(err);
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
        };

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
            let count = per_file_counts
                .entry(hit.relative_path.clone())
                .or_insert(0);
            *count = count.saturating_add(1);
            if *count > per_file_cap {
                capped_files.insert(hit.relative_path);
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
        let mut file_order: Vec<String> = Vec::new();
        let mut grouped: BTreeMap<String, Vec<RawMatch>> = BTreeMap::new();
        for hit in page_matches {
            if !grouped.contains_key(&hit.relative_path) {
                file_order.push(hit.relative_path.clone());
            }
            grouped
                .entry(hit.relative_path.clone())
                .or_default()
                .push(hit);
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
            } else {
                msg_parts.push("No matches found.".to_owned());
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
                "offset": offset,
                "limit": limit,
                "truncated": false,
                "has_more": false,
                "respect_gitignore": respect_gitignore,
                "include_hidden": include_hidden,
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

        let need_file_text =
            context_lines > 0 || self.provenance_recorder.is_some() || self.read_observer.is_some();
        let mut loaded_file_text_bytes: usize = 0;
        let mut rendered_text_bytes: usize = 0;
        let mut rendered_json_bytes: usize = 0;
        let mut rendered_match_count: usize = 0;
        let mut output_byte_capped = false;

        let mut output_sections = Vec::with_capacity(file_order.len());
        let mut matches_json = Vec::new();

        for rel_str in &file_order {
            if output_byte_capped {
                break;
            }
            let Some(file_hits) = grouped.get(rel_str) else {
                continue;
            };

            // Load at most ONE file at a time on demand within the cumulative byte budget (`CS-37`).
            let full_text: Option<String> = if need_file_text {
                let remaining_budget =
                    MAX_GREP_TOTAL_FILE_TEXT_BYTES.saturating_sub(loaded_file_text_bytes);
                let per_file_cap_bytes = MAX_GREP_FILE_BYTES.min(remaining_budget);
                let loaded = if per_file_cap_bytes == 0 {
                    None
                } else if collection.used_local_confined {
                    match registered_local {
                        Some(local) => {
                            read_local_utf8_bounded(&local.dir, rel_str, per_file_cap_bytes)?
                        }
                        None => None,
                    }
                } else if let Ok(rel_path) = RelativeResourcePath::parse(rel_str) {
                    fetch_full_utf8_via_broker(
                        &ctx,
                        &root_handle,
                        &rel_path,
                        per_file_cap_bytes,
                        epochs,
                    )
                    .await?
                } else {
                    None
                };
                if let Some(ref text_val) = loaded {
                    loaded_file_text_bytes = loaded_file_text_bytes.saturating_add(text_val.len());
                }
                loaded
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

            let mut display_rows: BTreeMap<u32, (bool, String)> = BTreeMap::new();
            let mut file_accepted_hits: usize = 0;
            let mut pending_text_bytes = rendered_text_bytes
                .saturating_add(section_sep_bytes)
                .saturating_add(header.len());

            for hit in file_hits {
                let mut candidate_rows: Vec<(u32, bool, String)> = Vec::new();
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
                            candidate_rows.push((line_no, is_match, truncate_grep_line(src_line)));
                        }
                    }
                } else {
                    candidate_rows.push((hit.line_number, true, hit.line_text.clone()));
                }

                let added_text_bytes: usize = candidate_rows
                    .iter()
                    .filter(|(line_no, _, _)| !display_rows.contains_key(line_no))
                    .map(|(line_no, _, line_text)| {
                        format_grep_row(use_hashline, *line_no, true, line_text)
                            .len()
                            .saturating_add(5)
                    })
                    .sum();
                let added_json_bytes = rel_str
                    .len()
                    .saturating_add(hit.line_text.len())
                    .saturating_add(MATCH_JSON_OVERHEAD_BYTES);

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

                let mut match_obj = serde_json::json!({
                    "path": rel_str,
                    "line_number": hit.line_number,
                    "line_text": hit.line_text,
                });
                if let (Some(col), Some(map)) = (hit.column, match_obj.as_object_mut()) {
                    map.insert("column".to_owned(), serde_json::Value::Number(col.into()));
                }
                matches_json.push(match_obj);

                for (line_no, is_match, line_text) in candidate_rows {
                    display_rows
                        .entry(line_no)
                        .and_modify(|(existing_match, _)| {
                            if is_match {
                                *existing_match = true;
                            }
                        })
                        .or_insert((is_match, line_text));
                }
            }

            if file_accepted_hits == 0 {
                break;
            }

            let mut section_lines = Vec::with_capacity(display_rows.len().saturating_add(2));
            section_lines.push(header);
            let mut prev_line: Option<u32> = None;
            let mut seen_lines = Vec::with_capacity(display_rows.len());
            for (line_no, (is_match, line_text)) in display_rows {
                if prev_line.is_some_and(|prev| line_no > prev.saturating_add(1)) {
                    section_lines.push("...".to_owned());
                }
                section_lines.push(format_grep_row(use_hashline, line_no, is_match, &line_text));
                seen_lines.push(line_no);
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

            // Emit read-provenance callbacks strictly for the rendered lines of this file.
            if let Ok(rel_path) = RelativeResourcePath::parse(rel_str) {
                if let Some(recorder) = &self.provenance_recorder {
                    recorder(&GrepProvenanceRecord {
                        root_handle: root_handle.clone(),
                        relative_path: rel_path,
                        file_text: full_text.clone(),
                        file_hash,
                        seen_lines: seen_lines.clone(),
                    });
                }
                if let (Some(observer), Some(ref text_val)) = (&self.read_observer, &full_text) {
                    observer(rel_str, text_val, Some(&seen_lines));
                }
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

        let truncated = has_more || !capped_files.is_empty();
        let capped_file_list: Vec<String> = capped_files.into_iter().collect();
        let mut details_json = serde_json::json!({
            "path": relative_path.as_str(),
            "pattern": input.pattern,
            "match_count": rendered_match_count,
            "total_matches": total_capped_matches,
            "file_count": rendered_file_count,
            "files_scanned": collection.files_scanned,
            "offset": offset,
            "limit": limit,
            "max_matches_per_file": per_file_cap,
            "context_lines": context_lines,
            "respect_gitignore": respect_gitignore,
            "include_hidden": include_hidden,
            "hashline": use_hashline,
            "truncated": truncated,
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
