//! The enhanced brokered `read_file` tool.
//!
//! Supports:
//! - Default `"workspace"` `root_handle` when omitted (explicit `root_handle` still works).
//! - Inline path selectors (`path.rs:10-50`, `path.rs:-20`, `path.rs:10-20,40-50`,
//!   `path.rs:conflicts`, `path.rs:raw`, and compounds like `path.rs:10-50:raw`).
//! - Fuzzy suffix-match path fallback on unique match (or suggestion list on ambiguous matches).
//! - Jupyter `.ipynb` clean editable cell projection (`# %% [code|markdown|raw] cell:N`).
//! - Real multimodal [`oms_contracts::ContentBlock::ImageRef`] return for raster images
//!   (PNG/JPEG/WebP/GIF) with bounded byte cap and optional [`ImageBlobRecorder`] persistence.
//! - Pluggable [`InternalUriResolver`] dispatch (`help://`, `skill://`, `local://`, `spill://`,
//!   `mcp://`, `proc://`, `rule://`, `memory://`) with fail-closed default when unregistered.

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use base64::Engine as _;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ConflictFootprint, ContentBlock, FsConstraints, MountMode,
    RelativeResourcePath, ResourceHandleId, SchedulingClass, SpeculationClass, ToolDescriptor,
    ToolInvocation, ToolOutput,
};
use oms_platform_fs_safe::SafeDir;
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::Deserialize;

use crate::{
    DEFAULT_ROOT_HANDLE, extract_fencing_epochs,
    hashline::{
        compute_hashline_tag, format_hashline_ranges, format_hashline_window, format_raw_ranges,
        normalize_lf_no_bom,
    },
    image_read::{
        DEFAULT_MAX_IMAGE_READ_BYTES, ImageBlobRecorder, clamp_max_image_bytes,
        has_image_extension, sniff_raster_image_mime,
    },
    notebook::{is_notebook_path, notebook_to_editable_text},
    read_selector::{
        ParsedReadSelector, ResolvedReadSelector, format_conflicts_view, parse_selector,
        scan_conflict_blocks, split_path_and_selector, split_uri_and_selector,
    },
    read_uri::{
        InternalUriReadOptions, build_image_tool_output, complete_displayed_lines_in_prefix,
        decode_utf8, execute_internal_uri_read, find_suffix_match_candidates, read_file_chunks,
        truncate_utf8_to_max_bytes,
    },
    resolve_root_handle,
    uri_resolver::{
        InternalUriResolver, ParsedInternalUri, UriClassification, classify_uri_prefix,
    },
    workspace_read,
};

/// Callback invoked after a full UTF-8 file read so host runtimes (e.g. `oms-next`)
/// can synchronize read tags and displayed line provenance with `oms-tool-edit`
/// without coupling the two tool crates.
///
/// Arguments: `(relative_path, full_lf_text, displayed_1based_lines_or_none_for_all)`.
pub type ReadFileObserver = Arc<dyn Fn(&str, &str, Option<&[u32]>) + Send + Sync>;

/// Default byte cap for `read_file` when `max_bytes` is omitted (256 KiB).
pub const DEFAULT_MAX_READ_BYTES: u32 = 256 * 1024;

/// Hard upper bound for a single raw `read_file` chunk (512 KiB, safely below 1 MiB wire frame cap
/// even after base64/JSON encoding).
pub const MAX_READ_BYTES_CAP: u32 = 512 * 1024;

/// Maximum full-file size supported for chunked hashline reads (4 MiB, matching `oms-tool-edit`).
pub const MAX_HASHLINE_FILE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadFileInput {
    #[serde(default)]
    root_handle: Option<String>,
    path: String,
    #[serde(default)]
    max_bytes: Option<u64>,
    #[serde(default)]
    offset: Option<u64>,
    #[serde(default)]
    hashline: Option<bool>,
    #[serde(default)]
    offset_line: Option<u32>,
    #[serde(default)]
    limit_lines: Option<u32>,
}

/// Read-only brokered file reading tool (`read_file`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ReadFileTool;

/// Configurable read-only brokered file reading tool (`read_file`) supporting hashline output
/// (`[PATH#TAG]\n1:LINE...`), host read observer callbacks, pluggable [`InternalUriResolver`]
/// dispatch, multimodal image blob persistence, and fuzzy suffix fallback.
#[derive(Clone)]
pub struct ObservableReadFileTool {
    default_hashline: bool,
    observer: Option<ReadFileObserver>,
    uri_resolver: Option<Arc<dyn InternalUriResolver>>,
    image_blob_recorder: Option<ImageBlobRecorder>,
    max_image_bytes: usize,
    fuzzy_suffix_fallback: bool,
    confined_roots: BTreeMap<ResourceHandleId, Arc<SafeDir>>,
}

impl Default for ObservableReadFileTool {
    fn default() -> Self {
        Self {
            default_hashline: false,
            observer: None,
            uri_resolver: None,
            image_blob_recorder: None,
            max_image_bytes: DEFAULT_MAX_IMAGE_READ_BYTES,
            fuzzy_suffix_fallback: true,
            confined_roots: BTreeMap::new(),
        }
    }
}

impl ObservableReadFileTool {
    /// Create an [`ObservableReadFileTool`] with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable or disable hashline `[PATH#TAG]\nN:LINE` formatting when callers omit `hashline`.
    pub const fn with_default_hashline(mut self, enabled: bool) -> Self {
        self.default_hashline = enabled;
        self
    }

    /// Attach an observer invoked after every complete UTF-8 file read.
    pub fn with_observer(mut self, observer: ReadFileObserver) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Attach a pluggable [`InternalUriResolver`] for `help://`, `skill://`, `local://`,
    /// `spill://`, `mcp://`, `proc://`, `rule://`, and `memory://` dispatch.
    pub fn with_uri_resolver(mut self, resolver: Arc<dyn InternalUriResolver>) -> Self {
        self.uri_resolver = Some(resolver);
        self
    }

    /// Attach an [`ImageBlobRecorder`] notified with `(blob_ref, media_type, bytes)` whenever
    /// `read_file` returns a multimodal [`ContentBlock::ImageRef`].
    pub fn with_image_blob_recorder(mut self, recorder: ImageBlobRecorder) -> Self {
        self.image_blob_recorder = Some(recorder);
        self
    }

    /// Configure the maximum byte size accepted for raster images (clamped to
    /// `1..=oms_provider_support::media::MAX_INLINE_IMAGE_BYTES`).
    pub const fn with_max_image_bytes(mut self, max_bytes: usize) -> Self {
        self.max_image_bytes = clamp_max_image_bytes(max_bytes);
        self
    }

    /// Enable or disable fuzzy suffix-match lookup on `NotFound` (default: `true`).
    pub const fn with_fuzzy_suffix_fallback(mut self, enabled: bool) -> Self {
        self.fuzzy_suffix_fallback = enabled;
        self
    }

    /// Register a confined [`SafeDir`] for suffix lookup fallback when `HostCapProxy::fs_glob`
    /// is not implemented by the active broker.
    pub fn with_confined_root(mut self, root_handle: ResourceHandleId, dir: Arc<SafeDir>) -> Self {
        self.confined_roots.insert(root_handle, dir);
        self
    }
}

struct ReadExecutionConfig<'cfg> {
    default_hashline: bool,
    observer: Option<&'cfg ReadFileObserver>,
    uri_resolver: Option<&'cfg Arc<dyn InternalUriResolver>>,
    image_blob_recorder: Option<&'cfg ImageBlobRecorder>,
    max_image_bytes: usize,
    fuzzy_suffix_fallback: bool,
    confined_roots: Option<&'cfg BTreeMap<ResourceHandleId, Arc<SafeDir>>>,
}

#[expect(
    clippy::expect_used,
    reason = "DEFAULT_ROOT_HANDLE is a constant valid handle id"
)]
fn read_file_descriptor(default_hashline: bool) -> ToolDescriptor {
    let description = if default_hashline {
        "Read a bounded file or internal URI (`help://`, `skill://`, `local://`, `spill://`, `mcp://`, `proc://`, `rule://`, `memory://`) via the OMS Host Capability Broker. Supports inline selectors (`path.rs:10-50`, `path.rs:-20`, `path.rs:10-20,40-50`, `path.rs:conflicts`, `path.rs:raw`), `.ipynb` editable cell views, and multimodal raster images. Defaults to hashline format (`[PATH#TAG]\\n1:LINE...`); pass `hashline: false` or `:raw` for raw text."
    } else {
        "Read a bounded file or internal URI (`help://`, `skill://`, `local://`, `spill://`, `mcp://`, `proc://`, `rule://`, `memory://`) via the OMS Host Capability Broker. Supports inline selectors (`path.rs:10-50`, `path.rs:-20`, `path.rs:10-20,40-50`, `path.rs:conflicts`, `path.rs:raw`), `.ipynb` editable cell views, and multimodal raster images. Pass `hashline: true` for `[PATH#TAG]\\n1:LINE...` numbered output."
    };
    ToolDescriptor {
        tool_id: "read_file".to_owned(),
        description: description.to_owned(),
        input_schema_json: serde_json::json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "root_handle": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Opaque host-authorized root directory handle (defaults to \"workspace\" when omitted)."
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Relative slash-separated file path beneath root_handle (with optional inline selector such as `:10-50`, `:-20`, `:10-20,40-50`, `:conflicts`, or `:raw`), or an internal URI (`help://`, `skill://`, `local://`, `spill://`, `mcp://`, `proc://`, `rule://`, `memory://`)."
                },
                "max_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_READ_BYTES_CAP,
                    "description": "Optional maximum number of bytes to read (defaults to 262144, capped at 524288)."
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional starting byte offset within the file (defaults to 0)."
                },
                "hashline": {
                    "type": "boolean",
                    "description": "Format UTF-8 output with `[PATH#TAG]` header and 1-based `N:LINE` numbering for the `edit` tool."
                },
                "offset_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional 1-indexed starting line number when returning hashline output."
                },
                "limit_lines": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional maximum number of lines to display when returning hashline output."
                }
            },
            "required": ["path"]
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
                max_read_bytes: Some(u64::from(MAX_READ_BYTES_CAP)),
                allow_list_dir: false,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        }],
    }
}

enum ParsedReadTarget {
    InternalUri {
        parsed_uri: ParsedInternalUri,
        selector: ParsedReadSelector,
    },
    Filesystem {
        root_handle: ResourceHandleId,
        relative_path: RelativeResourcePath,
        selector: ParsedReadSelector,
    },
}

struct ValidatedReadRequest {
    input: ReadFileInput,
    max_bytes: u32,
    offset: u64,
    target: ParsedReadTarget,
}

fn parse_read_file_request(
    arguments: &serde_json::Value,
) -> Result<ValidatedReadRequest, SdkError> {
    let input: ReadFileInput = serde_json::from_value(arguments.clone()).map_err(|error| {
        SdkError::InvalidArgument(format!("invalid read_file arguments: {error}"))
    })?;

    if matches!(input.offset_line, Some(0)) {
        return Err(SdkError::InvalidArgument(
            "read_file offset_line must be >= 1".into(),
        ));
    }
    if matches!(input.limit_lines, Some(0)) {
        return Err(SdkError::InvalidArgument(
            "read_file limit_lines must be >= 1".into(),
        ));
    }

    let max_bytes: u32 = match input.max_bytes {
        None => DEFAULT_MAX_READ_BYTES,
        Some(0) => {
            return Err(SdkError::InvalidArgument(
                "read_file max_bytes must be >= 1".into(),
            ));
        }
        Some(limit) => {
            u32::try_from(limit.min(u64::from(MAX_READ_BYTES_CAP))).unwrap_or(MAX_READ_BYTES_CAP)
        }
    };
    let offset = input.offset.unwrap_or(0);

    let target = match classify_uri_prefix(&input.path) {
        UriClassification::UnsupportedScheme { scheme } => {
            return Err(SdkError::InvalidArgument(format!(
                "unsupported URI scheme `{scheme}://` in read_file path"
            )));
        }
        UriClassification::Internal {
            scheme,
            body_offset,
        } => {
            let (base_uri, sel_str) = split_uri_and_selector(&input.path, body_offset);
            let selector = parse_selector(sel_str)?;
            validate_selector_combinations(&selector, &input, offset)?;
            let target = base_uri.get(body_offset..).unwrap_or("");
            let parsed_uri = ParsedInternalUri::new(scheme, target)?;
            ParsedReadTarget::InternalUri {
                parsed_uri,
                selector,
            }
        }
        UriClassification::FilesystemPath => {
            let root_handle = resolve_root_handle(input.root_handle.clone())?;
            let (base_path_str, sel_str) = split_path_and_selector(&input.path);
            let selector = parse_selector(sel_str)?;
            validate_selector_combinations(&selector, &input, offset)?;
            let relative_path = RelativeResourcePath::parse(base_path_str)?;
            if relative_path.is_root() {
                return Err(SdkError::InvalidArgument(
                    "read_file requires a non-empty relative file path".into(),
                ));
            }
            ParsedReadTarget::Filesystem {
                root_handle,
                relative_path,
                selector,
            }
        }
    };

    Ok(ValidatedReadRequest {
        input,
        max_bytes,
        offset,
        target,
    })
}

fn read_file_invocation_capabilities(
    arguments: &serde_json::Value,
) -> Result<Vec<CapabilitySpec>, SdkError> {
    let request = parse_read_file_request(arguments)?;
    match request.target {
        ParsedReadTarget::InternalUri { .. } => Ok(Vec::new()),
        ParsedReadTarget::Filesystem {
            root_handle,
            relative_path,
            ..
        } => Ok(vec![CapabilitySpec::FsRead {
            root_handle,
            subpath: Some(relative_path),
            constraints: FsConstraints {
                max_read_bytes: Some(u64::from(MAX_READ_BYTES_CAP)),
                allow_list_dir: false,
                allow_subdirectories: false,
                allowed_extensions: Vec::new(),
            },
        }]),
    }
}

fn read_file_invocation_footprint(arguments: &serde_json::Value) -> Option<ConflictFootprint> {
    if let Some(path) = arguments.get("path").and_then(serde_json::Value::as_str) {
        if !matches!(classify_uri_prefix(path), UriClassification::FilesystemPath) {
            return None;
        }
    }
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

async fn execute_read_file(
    invocation: ToolInvocation,
    ctx: ToolExecutionContext,
    cfg: ReadExecutionConfig<'_>,
) -> Result<ToolOutput, SdkError> {
    if ctx.cancel.is_cancelled() {
        return Err(SdkError::Cancelled(
            "read_file cancelled before execution".into(),
        ));
    }

    let request = parse_read_file_request(&invocation.arguments_json)?;
    let input = request.input;
    let max_bytes = request.max_bytes;
    let offset = request.offset;
    let max_len = max_bytes as usize;

    let (root_handle, mut relative_path, selector) = match request.target {
        ParsedReadTarget::InternalUri {
            parsed_uri,
            selector,
        } => {
            let wants_hashline = compute_wants_hashline(&selector, &input, cfg.default_hashline);
            return execute_internal_uri_read(
                parsed_uri,
                selector,
                InternalUriReadOptions {
                    uri_resolver: cfg.uri_resolver,
                    wants_hashline,
                    offset,
                    offset_line: input.offset_line,
                    limit_lines: input.limit_lines,
                    max_len,
                },
                &invocation,
                &ctx,
            )
            .await;
        }
        ParsedReadTarget::Filesystem {
            root_handle,
            relative_path,
            selector,
        } => (root_handle, relative_path, selector),
    };

    let wants_hashline = compute_wants_hashline(&selector, &input, cfg.default_hashline);
    let (lease_epoch, policy_epoch, capability_epoch) = extract_fencing_epochs(&invocation);

    ctx.progress
        .emit(
            format!(
                "reading {} via host capability broker",
                relative_path.as_str()
            ),
            None,
            None,
        )
        .await?;

    if ctx.cancel.is_cancelled() {
        return Err(SdkError::Cancelled(
            "read_file cancelled before broker host call".into(),
        ));
    }

    let is_notebook_candidate =
        is_notebook_path(relative_path.as_str()) && offset == 0 && !selector.is_raw();
    let is_image_candidate = has_image_extension(relative_path.as_str())
        && offset == 0
        && !selector.is_raw()
        && input.hashline != Some(true)
        && input.offset_line.is_none()
        && input.limit_lines.is_none()
        && matches!(selector, ParsedReadSelector::None);

    let needs_whole_file =
        (wants_hashline || !matches!(selector, ParsedReadSelector::None) || is_notebook_candidate)
            && offset == 0;
    let must_have_whole_file = input.hashline == Some(true)
        || input.offset_line.is_some()
        || input.limit_lines.is_some()
        || !matches!(selector, ParsedReadSelector::None | ParsedReadSelector::Raw);

    let read_cap_limit = if is_image_candidate {
        cfg.max_image_bytes
    } else if needs_whole_file {
        MAX_HASHLINE_FILE_BYTES
    } else {
        max_len
    };

    // Attempt brokered read; on `NotFound`, try unique fuzzy suffix fallback if enabled.
    let mut suffix_resolution: Option<(String, String)> = None;
    let read_result = read_file_chunks(
        &ctx,
        &root_handle,
        &relative_path,
        offset,
        max_bytes,
        needs_whole_file || is_image_candidate,
        must_have_whole_file,
        is_image_candidate,
        read_cap_limit,
        (lease_epoch, policy_epoch, capability_epoch),
    )
    .await;

    let (raw_bytes, mut truncated, total_size) = match read_result {
        Ok(loaded) => loaded,
        Err(SdkError::NotFound(orig_msg)) if cfg.fuzzy_suffix_fallback => {
            let candidates = find_suffix_match_candidates(
                &ctx,
                &root_handle,
                &relative_path,
                &invocation.granted_capabilities,
                cfg.confined_roots,
                (lease_epoch, policy_epoch, capability_epoch),
            )
            .await?;
            match candidates.as_slice() {
                [unique] => {
                    let resolved = RelativeResourcePath::parse(unique)?;
                    suffix_resolution = Some((
                        relative_path.as_str().to_owned(),
                        resolved.as_str().to_owned(),
                    ));
                    relative_path = resolved;

                    let retry_is_notebook = is_notebook_path(relative_path.as_str())
                        && offset == 0
                        && !selector.is_raw();
                    let retry_is_image = has_image_extension(relative_path.as_str())
                        && offset == 0
                        && !selector.is_raw()
                        && input.hashline != Some(true)
                        && input.offset_line.is_none()
                        && input.limit_lines.is_none()
                        && matches!(selector, ParsedReadSelector::None);
                    let retry_whole = (wants_hashline
                        || !matches!(selector, ParsedReadSelector::None)
                        || retry_is_notebook)
                        && offset == 0;
                    let retry_limit = if retry_is_image {
                        cfg.max_image_bytes
                    } else if retry_whole {
                        MAX_HASHLINE_FILE_BYTES
                    } else {
                        max_len
                    };
                    read_file_chunks(
                        &ctx,
                        &root_handle,
                        &relative_path,
                        offset,
                        max_bytes,
                        retry_whole || retry_is_image,
                        must_have_whole_file,
                        retry_is_image,
                        retry_limit,
                        (lease_epoch, policy_epoch, capability_epoch),
                    )
                    .await?
                }
                many if many.len() > 1 => {
                    return Err(SdkError::NotFound(format!(
                        "file `{}` not found; did you mean one of: {}?",
                        relative_path.as_str(),
                        many.join(", ")
                    )));
                }
                _ => return Err(SdkError::NotFound(orig_msg)),
            }
        }
        Err(err) => return Err(err),
    };

    // 3. Multimodal raster image handling (`ContentBlock::ImageRef`).
    let can_emit_image = offset == 0
        && !truncated
        && !selector.is_raw()
        && input.hashline != Some(true)
        && input.offset_line.is_none()
        && input.limit_lines.is_none()
        && matches!(selector, ParsedReadSelector::None)
        && raw_bytes.len() <= cfg.max_image_bytes;

    if can_emit_image {
        if let Some(mime) = sniff_raster_image_mime(&raw_bytes) {
            return build_image_tool_output(
                &relative_path,
                mime,
                &raw_bytes,
                total_size,
                suffix_resolution.as_ref(),
                cfg.image_blob_recorder,
                &ctx,
            )
            .await;
        }
    }

    // 4. UTF-8 decode or binary base64 fallback.
    let mut bytes_read = raw_bytes.len() as u64;
    let (raw_text, encoding) = match decode_utf8(raw_bytes, truncated) {
        Ok(text) => {
            bytes_read = text.len() as u64;
            (text, "utf-8")
        }
        Err(mut raw) => {
            if raw.len() > max_len {
                raw.truncate(max_len);
                bytes_read = raw.len() as u64;
                truncated = true;
            }
            let encoded = base64::engine::general_purpose::STANDARD.encode(raw);
            (encoded, "base64")
        }
    };

    let full_utf8 = encoding == "utf-8" && offset == 0 && !truncated;
    let mut file_hash_opt: Option<String> = None;
    let mut format_label = "raw";
    let mut notebook_meta: Option<(usize, Option<String>)> = None;
    let mut notebook_parse_error: Option<String> = None;
    let mut conflict_blocks_json: Option<Vec<serde_json::Value>> = None;

    let text = if full_utf8 {
        let (effective_raw, projected_notebook) =
            if is_notebook_path(relative_path.as_str()) && !selector.is_raw() {
                match notebook_to_editable_text(&raw_text, relative_path.as_str()) {
                    Ok(projection) => {
                        notebook_meta = Some((projection.cell_count, projection.language));
                        (projection.text, true)
                    }
                    Err(err) => {
                        notebook_parse_error = Some(err.to_string());
                        (raw_text, false)
                    }
                }
            } else {
                (raw_text, false)
            };

        let lf_text = normalize_lf_no_bom(&effective_raw);
        let tag = compute_hashline_tag(&lf_text);
        file_hash_opt = Some(tag.clone());
        let total_lines = u32::try_from(lf_text.lines().count()).unwrap_or(u32::MAX);
        let resolved_selector = selector.resolve_tail(total_lines);

        match resolved_selector {
            ResolvedReadSelector::Conflicts => {
                format_label = "conflicts";
                let blocks = scan_conflict_blocks(&lf_text);
                conflict_blocks_json = Some(
                    blocks
                        .iter()
                        .enumerate()
                        .map(|(idx, block)| {
                            serde_json::json!({
                                "index": idx.saturating_add(1),
                                "start_line": block.start_line,
                                "separator_line": block.separator_line,
                                "end_line": block.end_line,
                                "ours_label": block.ours_label,
                                "theirs_label": block.theirs_label,
                            })
                        })
                        .collect(),
                );
                let (rendered, displayed, cut) =
                    format_conflicts_view(relative_path.as_str(), &tag, &lf_text, &blocks, max_len);
                truncated = cut;
                if let Some(obs) = cfg.observer {
                    obs(relative_path.as_str(), &lf_text, Some(&displayed));
                }
                rendered
            }
            ResolvedReadSelector::Lines { ranges, raw } => {
                if raw || !wants_hashline {
                    format_label = "raw";
                    let (rendered, displayed, cut) = format_raw_ranges(&lf_text, &ranges, max_len);
                    truncated = cut;
                    if let Some(obs) = cfg.observer {
                        obs(relative_path.as_str(), &lf_text, Some(&displayed));
                    }
                    rendered
                } else {
                    format_label = "hashline";
                    let window = format_hashline_ranges(
                        relative_path.as_str(),
                        &tag,
                        &lf_text,
                        &ranges,
                        max_len,
                    );
                    truncated = window.is_cut;
                    if let Some(obs) = cfg.observer {
                        obs(
                            relative_path.as_str(),
                            &lf_text,
                            window.displayed.as_deref(),
                        );
                    }
                    window.text
                }
            }
            ResolvedReadSelector::Raw => {
                format_label = "raw";
                let out = truncate_utf8_to_max_bytes(effective_raw, max_len, &mut truncated);
                if truncated {
                    bytes_read = out.len() as u64;
                }
                if let Some(obs) = cfg.observer {
                    if truncated {
                        let displayed = complete_displayed_lines_in_prefix(&lf_text, &out);
                        obs(relative_path.as_str(), &lf_text, Some(&displayed));
                    } else {
                        obs(relative_path.as_str(), &lf_text, None);
                    }
                }
                out
            }
            ResolvedReadSelector::None => {
                if wants_hashline {
                    format_label = "hashline";
                    let window = format_hashline_window(
                        relative_path.as_str(),
                        &tag,
                        &lf_text,
                        input.offset_line,
                        input.limit_lines,
                        max_len,
                    );
                    truncated = window.is_cut;
                    if let Some(obs) = cfg.observer {
                        obs(
                            relative_path.as_str(),
                            &lf_text,
                            window.displayed.as_deref(),
                        );
                    }
                    window.text
                } else {
                    if projected_notebook {
                        format_label = "notebook";
                    }
                    let out = truncate_utf8_to_max_bytes(effective_raw, max_len, &mut truncated);
                    if truncated {
                        bytes_read = out.len() as u64;
                    }
                    if let Some(obs) = cfg.observer {
                        if truncated {
                            let displayed = complete_displayed_lines_in_prefix(&lf_text, &out);
                            obs(relative_path.as_str(), &lf_text, Some(&displayed));
                        } else {
                            obs(relative_path.as_str(), &lf_text, None);
                        }
                    }
                    out
                }
            }
        }
    } else {
        raw_text
    };

    ctx.progress
        .emit(
            format!("read {bytes_read} bytes from {}", relative_path.as_str()),
            Some(bytes_read),
            Some(total_size),
        )
        .await?;

    let mut details_json = serde_json::json!({
        "path": relative_path.as_str(),
        "bytes_read": bytes_read,
        "truncated": truncated,
        "total_size_bytes": total_size,
        "encoding": encoding,
        "offset": offset,
        "format": format_label,
    });

    if let Some(map) = details_json.as_object_mut() {
        if let Some(tag) = file_hash_opt {
            map.insert("file_hash".to_owned(), serde_json::Value::String(tag));
        }
        if let Some((from, to)) = suffix_resolution {
            map.insert(
                "resolved_path".to_owned(),
                serde_json::Value::String(to.clone()),
            );
            map.insert(
                "suffix_resolution".to_owned(),
                serde_json::json!({ "from": from, "to": to }),
            );
        }
        if let Some((cell_count, language)) = notebook_meta {
            map.insert("notebook".to_owned(), serde_json::Value::Bool(true));
            map.insert(
                "cell_count".to_owned(),
                serde_json::Value::Number(cell_count.into()),
            );
            if let Some(lang) = language {
                map.insert(
                    "notebook_language".to_owned(),
                    serde_json::Value::String(lang),
                );
            }
        }
        if let Some(err_msg) = notebook_parse_error {
            map.insert(
                "notebook_parse_error".to_owned(),
                serde_json::Value::String(err_msg),
            );
        }
        if let Some(conflicts) = conflict_blocks_json {
            map.insert(
                "conflict_count".to_owned(),
                serde_json::Value::Number(conflicts.len().into()),
            );
            map.insert("conflicts".to_owned(), serde_json::Value::Array(conflicts));
        }
    }

    Ok(ToolOutput {
        content_blocks: vec![ContentBlock::Text { text }],
        details_json,
        is_error: false,
        artifacts: Vec::new(),
    })
}

fn validate_selector_combinations(
    selector: &ParsedReadSelector,
    input: &ReadFileInput,
    offset: u64,
) -> Result<(), SdkError> {
    if input.hashline == Some(true) && offset > 0 {
        return Err(SdkError::InvalidArgument(
            "read_file cannot combine byte offset > 0 with hashline: true; use offset_line/limit_lines instead"
                .into(),
        ));
    }
    if (input.offset_line.is_some() || input.limit_lines.is_some()) && offset > 0 {
        return Err(SdkError::InvalidArgument(
            "read_file cannot combine byte offset > 0 with offset_line/limit_lines".into(),
        ));
    }
    if selector.is_raw() && input.hashline == Some(true) {
        return Err(SdkError::InvalidArgument(
            "read_file cannot combine `:raw` selector with `hashline: true`".into(),
        ));
    }
    if !matches!(selector, ParsedReadSelector::None | ParsedReadSelector::Raw) && offset > 0 {
        return Err(SdkError::InvalidArgument(
            "read_file cannot combine byte offset > 0 with an inline line or conflicts selector"
                .into(),
        ));
    }
    if matches!(
        selector,
        ParsedReadSelector::Lines { .. }
            | ParsedReadSelector::Tail { .. }
            | ParsedReadSelector::Conflicts
    ) && (input.offset_line.is_some() || input.limit_lines.is_some())
    {
        return Err(SdkError::InvalidArgument(
            "read_file cannot combine an inline line/conflicts selector with explicit offset_line/limit_lines"
                .into(),
        ));
    }
    Ok(())
}

fn compute_wants_hashline(
    selector: &ParsedReadSelector,
    input: &ReadFileInput,
    default_hashline: bool,
) -> bool {
    if selector.is_raw() {
        return false;
    }
    if let Some(explicit) = input.hashline {
        return explicit;
    }
    default_hashline
        || input.offset_line.is_some()
        || input.limit_lines.is_some()
        || matches!(
            selector,
            ParsedReadSelector::Lines { .. } | ParsedReadSelector::Tail { .. }
        )
}

#[async_trait]
impl Tool for ReadFileTool {
    fn descriptor(&self) -> ToolDescriptor {
        read_file_descriptor(false)
    }

    fn invocation_capabilities(
        &self,
        arguments: &serde_json::Value,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        read_file_invocation_capabilities(arguments)
    }

    fn invocation_footprint(&self, arguments: &serde_json::Value) -> Option<ConflictFootprint> {
        read_file_invocation_footprint(arguments)
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        execute_read_file(
            invocation,
            ctx,
            ReadExecutionConfig {
                default_hashline: false,
                observer: None,
                uri_resolver: None,
                image_blob_recorder: None,
                max_image_bytes: DEFAULT_MAX_IMAGE_READ_BYTES,
                fuzzy_suffix_fallback: true,
                confined_roots: None,
            },
        )
        .await
    }
}

#[async_trait]
impl Tool for ObservableReadFileTool {
    fn descriptor(&self) -> ToolDescriptor {
        read_file_descriptor(self.default_hashline)
    }

    fn invocation_capabilities(
        &self,
        arguments: &serde_json::Value,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        read_file_invocation_capabilities(arguments)
    }

    fn invocation_footprint(&self, arguments: &serde_json::Value) -> Option<ConflictFootprint> {
        read_file_invocation_footprint(arguments)
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        execute_read_file(
            invocation,
            ctx,
            ReadExecutionConfig {
                default_hashline: self.default_hashline,
                observer: self.observer.as_ref(),
                uri_resolver: self.uri_resolver.as_ref(),
                image_blob_recorder: self.image_blob_recorder.as_ref(),
                max_image_bytes: self.max_image_bytes,
                fuzzy_suffix_fallback: self.fuzzy_suffix_fallback,
                confined_roots: Some(&self.confined_roots),
            },
        )
        .await
    }
}
