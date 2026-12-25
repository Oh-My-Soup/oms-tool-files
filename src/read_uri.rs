//! Internal URI read execution and multimodal image output formatting helpers for `read_file`.

use std::{string::FromUtf8Error, sync::Arc};

use oms_contracts::{
    BlobRef, CapabilitySpec, ContentBlock, ContentDigest, RelativeResourcePath, ResourceHandleId,
    ToolArtifact, ToolInvocation, ToolOutput,
};
use oms_provider_support::media::AllowedImageMime;
use oms_sdk::{
    EpochSnapshot, HostFsEntryKind, HostFsGlobRequest, HostFsReadRequest, SdkError,
    ToolExecutionContext,
    fs_grant::{authorize_fs_glob, authorize_fs_read},
};

use crate::{
    MAX_HASHLINE_FILE_BYTES, MAX_READ_BYTES_CAP,
    glob_filter::escape_glob_literal,
    hashline::{
        compute_hashline_tag, format_hashline_ranges, format_hashline_window, format_raw_ranges,
        normalize_lf_no_bom,
    },
    image_read::{ImageBlobRecorder, sniff_image_dimensions},
    read_selector::{
        LineRange, ParsedReadSelector, ResolvedReadSelector, format_conflicts_view,
        scan_conflict_blocks,
    },
    uri_resolver::{InternalUriResolver, ParsedInternalUri, ResolvedInternalContent},
};

/// Maximum candidate suffix matches surfaced when a missing path matches workspace files.
const MAX_FUZZY_SUFFIX_CANDIDATES: u32 = 5;

/// Maximum suffix candidates probed against `HostCapProxy::fs_read` before stopping (`CS-37`).
const MAX_SUFFIX_CANDIDATE_PROBES: usize = 32;

pub(crate) fn truncate_utf8_to_max_bytes(
    mut text: String,
    max_len: usize,
    truncated: &mut bool,
) -> String {
    if text.len() <= max_len {
        return text;
    }
    let mut cut = max_len;
    while cut > 0 && !text.is_char_boundary(cut) {
        cut = cut.saturating_sub(1);
    }
    text.truncate(cut);
    *truncated = true;
    text
}

/// Compute the 1-based line numbers from `lf_full` that were completely displayed within a
/// byte-truncated prefix `truncated_raw`.
pub(crate) fn complete_displayed_lines_in_prefix(lf_full: &str, truncated_raw: &str) -> Vec<u32> {
    let lf_prefix = normalize_lf_no_bom(truncated_raw);
    if lf_prefix.is_empty() {
        return Vec::new();
    }
    let mut complete_lines = lf_prefix.bytes().filter(|&byte| byte == b'\n').count();
    if !lf_prefix.ends_with('\n') {
        let next_byte = lf_full.as_bytes().get(lf_prefix.len()).copied();
        if next_byte.is_none() || next_byte == Some(b'\n') {
            complete_lines = complete_lines.saturating_add(1);
        }
    }
    let count_u32 = u32::try_from(complete_lines).unwrap_or(u32::MAX);
    (1..=count_u32).collect()
}

/// Format a read-only notebook cell view within `max_bytes`, cutting only on line boundaries
/// and appending an explicit truncation notice when content is omitted.
pub(crate) fn format_notebook_cell_view_bounded(
    lf_text: &str,
    ranges: Option<&[LineRange]>,
    max_bytes: usize,
) -> (String, bool) {
    let (mut rendered, cut) = if let Some(selected) = ranges {
        let (text, _, was_cut) = format_raw_ranges(lf_text, selected, max_bytes);
        (text, was_cut)
    } else if lf_text.len() <= max_bytes {
        (lf_text.to_owned(), false)
    } else {
        let mut out = String::new();
        let mut left = max_bytes;
        let mut was_cut = false;
        for line in lf_text.lines() {
            let row_start = out.len();
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(line);
            let row_len = out.len().saturating_sub(row_start);
            let Some(rest) = left.checked_sub(row_len) else {
                out.truncate(row_start);
                was_cut = true;
                break;
            };
            left = rest;
        }
        (out, was_cut)
    };

    if cut {
        let notice = if rendered.is_empty() {
            "… (notebook cell view truncated: line exceeds `max_bytes`; pass `hashline: true` with `offset_line`/`limit_lines` to read numbered JSON lines with `[PATH#TAG]` for `edit`)"
        } else {
            "\n… (notebook cell view truncated at `max_bytes`; pass `hashline: true` with `offset_line`/`limit_lines` to read numbered JSON lines with `[PATH#TAG]` for `edit`)"
        };
        rendered.push_str(notice);
    }

    (rendered, cut)
}

/// Output of rendering a resolved read selector against complete UTF-8 text.
pub(crate) struct RenderedTextSelection {
    pub(crate) text: String,
    pub(crate) format_label: &'static str,
    pub(crate) truncated: bool,
    pub(crate) bytes_read_override: Option<u64>,
    pub(crate) displayed_lines: Option<Vec<u32>>,
    pub(crate) conflict_blocks_json: Option<Vec<serde_json::Value>>,
}

/// Shared selector rendering options for both filesystem and internal URI text reads (`CS-85`).
#[derive(Clone, Copy)]
pub(crate) struct TextRenderOptions {
    pub(crate) wants_hashline: bool,
    pub(crate) offset_line: Option<u32>,
    pub(crate) limit_lines: Option<u32>,
    pub(crate) max_len: usize,
}

/// Render a [`ResolvedReadSelector`] against complete UTF-8 text (`raw_text` and its
/// LF-normalized form `lf_text`), returning formatted text plus observer/metadata outputs.
pub(crate) fn render_resolved_text_selection(
    display_path: &str,
    tag: &str,
    raw_text: String,
    lf_text: &str,
    resolved_selector: ResolvedReadSelector,
    opts: TextRenderOptions,
) -> RenderedTextSelection {
    match resolved_selector {
        ResolvedReadSelector::Conflicts => {
            let blocks = scan_conflict_blocks(lf_text);
            let conflicts_json = blocks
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
                .collect();
            let (text, displayed, truncated) =
                format_conflicts_view(display_path, tag, lf_text, &blocks, opts.max_len);
            RenderedTextSelection {
                text,
                format_label: "conflicts",
                truncated,
                bytes_read_override: None,
                displayed_lines: Some(displayed),
                conflict_blocks_json: Some(conflicts_json),
            }
        }
        ResolvedReadSelector::Lines { ranges, raw } => {
            if raw || !opts.wants_hashline {
                let (text, displayed, truncated) =
                    format_raw_ranges(lf_text, &ranges, opts.max_len);
                RenderedTextSelection {
                    text,
                    format_label: "raw",
                    truncated,
                    bytes_read_override: None,
                    displayed_lines: Some(displayed),
                    conflict_blocks_json: None,
                }
            } else {
                let window =
                    format_hashline_ranges(display_path, tag, lf_text, &ranges, opts.max_len);
                RenderedTextSelection {
                    text: window.text,
                    format_label: "hashline",
                    truncated: window.is_cut,
                    bytes_read_override: None,
                    displayed_lines: window.displayed,
                    conflict_blocks_json: None,
                }
            }
        }
        ResolvedReadSelector::Raw => render_raw_whole_text(raw_text, lf_text, opts.max_len),
        ResolvedReadSelector::WholeFile => {
            if opts.wants_hashline {
                let window = format_hashline_window(
                    display_path,
                    tag,
                    lf_text,
                    opts.offset_line,
                    opts.limit_lines,
                    opts.max_len,
                );
                RenderedTextSelection {
                    text: window.text,
                    format_label: "hashline",
                    truncated: window.is_cut,
                    bytes_read_override: None,
                    displayed_lines: window.displayed,
                    conflict_blocks_json: None,
                }
            } else {
                render_raw_whole_text(raw_text, lf_text, opts.max_len)
            }
        }
    }
}

fn render_raw_whole_text(raw_text: String, lf_text: &str, max_len: usize) -> RenderedTextSelection {
    let mut truncated = false;
    let out = truncate_utf8_to_max_bytes(raw_text, max_len, &mut truncated);
    let bytes_read_override = truncated.then_some(out.len() as u64);
    let displayed_lines = truncated.then(|| complete_displayed_lines_in_prefix(lf_text, &out));
    RenderedTextSelection {
        text: out,
        format_label: "raw",
        truncated,
        bytes_read_override,
        displayed_lines,
        conflict_blocks_json: None,
    }
}

pub(crate) async fn find_suffix_match_candidates(
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    missing_path: &RelativeResourcePath,
    granted_capabilities: &[CapabilitySpec],
    epochs: EpochSnapshot,
) -> Result<Vec<String>, SdkError> {
    // Fail closed (`CS-34`): require an explicit recursive root glob grant; empty grants never bypass.
    if !authorize_fs_glob(
        granted_capabilities,
        root_handle,
        &RelativeResourcePath::root(),
        true,
    ) {
        return Ok(Vec::new());
    }

    let suffix = missing_path.as_str();
    let suffix_slash = format!("/{suffix}");
    let escaped = escape_glob_literal(suffix);
    let glob_pattern = format!("**/{escaped}");

    let broker_glob = ctx
        .host_caps
        .fs_glob(HostFsGlobRequest {
            root_handle: root_handle.clone(),
            relative_path: RelativeResourcePath::root(),
            pattern: glob_pattern,
            max_results: MAX_FUZZY_SUFFIX_CANDIDATES.saturating_add(1),
            include_hidden: false,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
        .await;

    let mut raw_matches: Vec<String> = match broker_glob {
        Ok(resp) => resp
            .entries
            .into_iter()
            .filter(|entry| entry.kind == HostFsEntryKind::File)
            .map(|entry| entry.relative_path.as_str().to_owned())
            .filter(|path| path == suffix || path.ends_with(&suffix_slash))
            .collect(),
        Err(SdkError::StaleEpoch(msg)) => return Err(SdkError::StaleEpoch(msg)),
        Err(_) => return Ok(Vec::new()),
    };

    raw_matches.sort();
    raw_matches.dedup();

    // Authorize every surfaced candidate against granted capabilities and `fs_read` so
    // restricted subpaths, extensions, or subdirectories are never leaked in error suggestions.
    let mut authorized = Vec::new();
    for candidate in raw_matches.into_iter().take(MAX_SUFFIX_CANDIDATE_PROBES) {
        let Ok(cand_path) = RelativeResourcePath::parse(&candidate) else {
            continue;
        };
        if !authorize_fs_read(granted_capabilities, root_handle, &cand_path, 1) {
            continue;
        }
        match ctx
            .host_caps
            .fs_read(HostFsReadRequest {
                root_handle: root_handle.clone(),
                relative_path: cand_path,
                offset: 0,
                max_bytes: 1,
                lease_epoch: epochs.lease_epoch,
                policy_epoch: epochs.policy_epoch,
                capability_epoch: epochs.capability_epoch,
            })
            .await
        {
            Ok(_) => {
                authorized.push(candidate);
                if authorized.len() >= MAX_FUZZY_SUFFIX_CANDIDATES as usize {
                    break;
                }
            }
            Err(SdkError::StaleEpoch(msg)) => return Err(SdkError::StaleEpoch(msg)),
            Err(_) => {}
        }
    }

    Ok(authorized)
}

pub(crate) async fn build_image_tool_output(
    relative_path: &RelativeResourcePath,
    mime: AllowedImageMime,
    raw_bytes: &[u8],
    total_size: u64,
    recorder: Option<&ImageBlobRecorder>,
    ctx: &ToolExecutionContext,
) -> Result<ToolOutput, SdkError> {
    let media_type = mime.as_mime_str();
    let Some(callback) = recorder else {
        return Err(SdkError::CapabilityDenied(format!(
            "cannot display image `{}` ({media_type}): this session cannot show images because no image blob recorder is attached",
            relative_path.as_str()
        )));
    };

    let digest = ContentDigest::sha256_of(raw_bytes);
    let blob_ref = BlobRef::from_sha256_digest(&digest);
    callback(&blob_ref, media_type, raw_bytes)?;

    let bytes_read = raw_bytes.len() as u64;
    ctx.progress
        .emit(
            format!(
                "read image {} ({media_type}, {bytes_read} bytes)",
                relative_path.as_str()
            ),
            Some(bytes_read),
            Some(total_size),
        )
        .await?;

    let dimensions = sniff_image_dimensions(raw_bytes, mime);
    let summary = match dimensions {
        Some(dims) => format!(
            "Read image `{}` ({media_type}, {}x{}, {bytes_read} bytes, {blob_ref})",
            relative_path.as_str(),
            dims.width,
            dims.height
        ),
        None => format!(
            "Read image `{}` ({media_type}, {bytes_read} bytes, {blob_ref})",
            relative_path.as_str()
        ),
    };

    let mut details_json = serde_json::json!({
        "path": relative_path.as_str(),
        "bytes_read": bytes_read,
        "truncated": false,
        "total_size_bytes": total_size,
        "encoding": "image",
        "offset": 0,
        "format": "image",
        "media_type": media_type,
        "blob_ref": blob_ref.as_str(),
    });
    if let Some(map) = details_json.as_object_mut() {
        if let Some(dims) = dimensions {
            map.insert(
                "width".to_owned(),
                serde_json::Value::Number(dims.width.into()),
            );
            map.insert(
                "height".to_owned(),
                serde_json::Value::Number(dims.height.into()),
            );
        }
    }

    Ok(ToolOutput {
        content_blocks: vec![
            ContentBlock::Text { text: summary },
            ContentBlock::ImageRef {
                blob_ref: blob_ref.clone(),
                media_type: media_type.to_owned(),
            },
        ],
        details_json,
        is_error: false,
        artifacts: vec![ToolArtifact {
            name: relative_path.as_str().to_owned(),
            media_type: media_type.to_owned(),
            blob_ref,
            digest,
            byte_size: bytes_read,
        }],
    })
}

pub(crate) struct InternalUriReadOptions<'opts> {
    pub(crate) uri_resolver: Option<&'opts Arc<dyn InternalUriResolver>>,
    pub(crate) wants_hashline: bool,
    pub(crate) offset: u64,
    pub(crate) offset_line: Option<u32>,
    pub(crate) limit_lines: Option<u32>,
    pub(crate) max_len: usize,
}

pub(crate) async fn execute_internal_uri_read(
    parsed_uri: ParsedInternalUri,
    selector: ParsedReadSelector,
    options: InternalUriReadOptions<'_>,
    invocation: &ToolInvocation,
    ctx: &ToolExecutionContext,
) -> Result<ToolOutput, SdkError> {
    let Some(resolver) = options.uri_resolver else {
        return Err(SdkError::CapabilityDenied(format!(
            "internal URI scheme `{}://` is not registered",
            parsed_uri.scheme.as_str()
        )));
    };

    ctx.progress
        .emit(
            format!("resolving internal URI {}", parsed_uri.canonical_uri),
            None,
            None,
        )
        .await?;

    let resource = resolver.resolve(&parsed_uri, invocation, ctx).await?;

    match resource.content {
        ResolvedInternalContent::Blocks(blocks) => {
            if options.offset > 0 {
                return Err(SdkError::InvalidArgument(
                    "read_file byte offset > 0 is not supported for non-text internal URI blocks"
                        .into(),
                ));
            }
            let mut details_json = serde_json::json!({
                "path": resource.display_path,
                "uri": parsed_uri.canonical_uri,
                "scheme": parsed_uri.scheme.as_str(),
                "media_type": resource.media_type.unwrap_or_else(|| "application/octet-stream".to_owned()),
                "format": "blocks",
                "offset": 0,
                "truncated": false,
            });
            merge_metadata(&mut details_json, resource.metadata);
            Ok(ToolOutput {
                content_blocks: blocks,
                details_json,
                is_error: false,
                artifacts: Vec::new(),
            })
        }
        ResolvedInternalContent::Text(raw_text) => {
            let total_size = raw_text.len() as u64;
            if options.offset > 0 {
                let (text, truncated) =
                    slice_utf8_at_offset(&raw_text, options.offset, options.max_len)?;
                let bytes_read = text.len() as u64;
                let mut details_json = serde_json::json!({
                    "path": resource.display_path,
                    "uri": parsed_uri.canonical_uri,
                    "scheme": parsed_uri.scheme.as_str(),
                    "media_type": resource.media_type.unwrap_or_else(|| "text/plain".to_owned()),
                    "bytes_read": bytes_read,
                    "total_size_bytes": total_size,
                    "truncated": truncated,
                    "encoding": "utf-8",
                    "offset": options.offset,
                    "format": "raw",
                });
                merge_metadata(&mut details_json, resource.metadata);
                return Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text { text }],
                    details_json,
                    is_error: false,
                    artifacts: Vec::new(),
                });
            }

            let lf_text = normalize_lf_no_bom(&raw_text);
            let tag = compute_hashline_tag(&lf_text);
            let total_lines = u32::try_from(lf_text.lines().count()).unwrap_or(u32::MAX);
            let resolved_selector = selector.resolve_tail(total_lines);

            let rendered = render_resolved_text_selection(
                &resource.display_path,
                &tag,
                raw_text,
                &lf_text,
                resolved_selector,
                TextRenderOptions {
                    wants_hashline: options.wants_hashline,
                    offset_line: options.offset_line,
                    limit_lines: options.limit_lines,
                    max_len: options.max_len,
                },
            );

            let bytes_read = rendered.text.len() as u64;
            let mut details_json = serde_json::json!({
                "path": resource.display_path,
                "uri": parsed_uri.canonical_uri,
                "scheme": parsed_uri.scheme.as_str(),
                "media_type": resource.media_type.unwrap_or_else(|| "text/plain".to_owned()),
                "bytes_read": bytes_read,
                "total_size_bytes": total_size,
                "truncated": rendered.truncated,
                "encoding": "utf-8",
                "offset": 0,
                "format": rendered.format_label,
                "file_hash": tag,
            });
            if let (Some(conflicts), Some(map)) =
                (rendered.conflict_blocks_json, details_json.as_object_mut())
            {
                map.insert(
                    "conflict_count".to_owned(),
                    serde_json::Value::Number(conflicts.len().into()),
                );
                map.insert("conflicts".to_owned(), serde_json::Value::Array(conflicts));
            }
            merge_metadata(&mut details_json, resource.metadata);

            Ok(ToolOutput {
                content_blocks: vec![ContentBlock::Text {
                    text: rendered.text,
                }],
                details_json,
                is_error: false,
                artifacts: Vec::new(),
            })
        }
    }
}

fn slice_utf8_at_offset(
    raw_text: &str,
    offset: u64,
    max_len: usize,
) -> Result<(String, bool), SdkError> {
    let total = raw_text.len();
    let start = usize::try_from(offset).unwrap_or(total).min(total);
    if start == total {
        return Ok((String::new(), false));
    }
    if !raw_text.is_char_boundary(start) {
        return Err(SdkError::InvalidArgument(format!(
            "read_file byte offset {offset} does not fall on a UTF-8 character boundary"
        )));
    }
    let mut end = start.saturating_add(max_len).min(total);
    while end > start && !raw_text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    let slice = raw_text.get(start..end).unwrap_or("");
    let truncated = end < total;
    Ok((slice.to_owned(), truncated))
}

fn merge_metadata(target: &mut serde_json::Value, extra: serde_json::Value) {
    if let (Some(dst), serde_json::Value::Object(src)) = (target.as_object_mut(), extra) {
        for (key, value) in src {
            dst.entry(key).or_insert(value);
        }
    }
}

/// How much of a workspace file `read_file_chunks` should load through the broker (`CS-83`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadExtent {
    /// Load a single bounded chunk (`max_bytes`) starting at `offset`.
    SingleChunk,
    /// Load up to `max_whole_bytes`, falling back to a single truncated chunk if oversized.
    BestEffortWholeFile { max_whole_bytes: usize },
    /// Require the entire file up to `max_whole_bytes`, failing with `InvalidArgument` if oversized.
    RequiredWholeFile { max_whole_bytes: usize },
    /// Require the entire image payload up to `max_image_bytes`, failing if oversized.
    ImageFile { max_image_bytes: usize },
}

impl ReadExtent {
    const fn whole_cap(self) -> Option<usize> {
        match self {
            Self::SingleChunk => None,
            Self::BestEffortWholeFile { max_whole_bytes }
            | Self::RequiredWholeFile { max_whole_bytes } => Some(max_whole_bytes),
            Self::ImageFile { max_image_bytes } => Some(max_image_bytes),
        }
    }
}

pub(crate) async fn read_file_chunks(
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    relative_path: &RelativeResourcePath,
    offset: u64,
    max_bytes: u32,
    extent: ReadExtent,
    epochs: EpochSnapshot,
) -> Result<(Vec<u8>, bool, u64), SdkError> {
    let max_len = max_bytes as usize;
    let whole_cap = extent.whole_cap();
    let mut raw_bytes = Vec::new();
    let truncated;
    let total_size;

    loop {
        let chunk_cap = match whole_cap {
            Some(cap) => {
                let remaining = cap.saturating_sub(raw_bytes.len());
                u32::try_from(remaining.saturating_add(1).min(MAX_READ_BYTES_CAP as usize))
                    .unwrap_or(MAX_READ_BYTES_CAP)
            }
            None => max_bytes,
        };
        let resp = ctx
            .host_caps
            .fs_read(HostFsReadRequest {
                root_handle: root_handle.clone(),
                relative_path: relative_path.clone(),
                offset: offset.saturating_add(raw_bytes.len() as u64),
                max_bytes: chunk_cap,
                lease_epoch: epochs.lease_epoch,
                policy_epoch: epochs.policy_epoch,
                capability_epoch: epochs.capability_epoch,
            })
            .await?;
        let is_empty_chunk = resp.content.is_empty();
        raw_bytes.extend_from_slice(&resp.content);

        let Some(cap) = whole_cap else {
            truncated = !resp.eof;
            total_size = resp.total_size;
            break;
        };
        let exceeds_limit = usize::try_from(resp.total_size).map_or(true, |total| total > cap)
            || raw_bytes.len() > cap;
        if exceeds_limit {
            match extent {
                ReadExtent::ImageFile { .. } => {
                    return Err(SdkError::InvalidArgument(format!(
                        "image file `{}` ({} bytes) exceeds maximum image read size ({cap} bytes)",
                        relative_path.as_str(),
                        resp.total_size
                    )));
                }
                ReadExtent::RequiredWholeFile { .. } => {
                    return Err(SdkError::InvalidArgument(format!(
                        "file `{}` ({} bytes) exceeds maximum hashline read size ({MAX_HASHLINE_FILE_BYTES} bytes); pass `hashline: false` with byte `offset`/`max_bytes` to inspect raw chunks",
                        relative_path.as_str(),
                        resp.total_size
                    )));
                }
                ReadExtent::BestEffortWholeFile { .. } | ReadExtent::SingleChunk => {
                    raw_bytes.truncate(max_len);
                }
            }
        }
        if exceeds_limit || resp.eof || is_empty_chunk {
            truncated = (raw_bytes.len() as u64) < resp.total_size;
            total_size = resp.total_size;
            break;
        }
    }

    Ok((raw_bytes, truncated, total_size))
}

/// The text of `bytes`, or the bytes if they are not UTF-8.
///
/// If more of the file follows, the last character can be incomplete. It is left out, so that the
/// next read can start with it.
pub(crate) fn decode_utf8(bytes: Vec<u8>, more_follows: bool) -> Result<String, Vec<u8>> {
    String::from_utf8(bytes).or_else(|error| {
        let complete = error.utf8_error().valid_up_to();
        let is_cut = error.utf8_error().error_len().is_none();
        let mut bytes = error.into_bytes();
        if more_follows && is_cut && complete > 0 {
            bytes.truncate(complete);
        }
        String::from_utf8(bytes).map_err(FromUtf8Error::into_bytes)
    })
}
