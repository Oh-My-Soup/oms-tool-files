//! Internal URI read execution and multimodal image output formatting helpers for `read_file`.

use std::{collections::BTreeMap, sync::Arc};

use oms_contracts::{
    BlobRef, CapabilityEpoch, ContentBlock, ContentDigest, LeaseEpoch, PolicyEpoch,
    RelativeResourcePath, ResourceHandleId, ToolArtifact, ToolInvocation, ToolOutput,
};
use oms_platform_fs_safe::{DEFAULT_WALK_MAX_DEPTH, EntryKind, SafeDir, WalkConfig, walk_confined};
use oms_provider_support::media::AllowedImageMime;
use oms_sdk::{HostFsEntryKind, HostFsGlobRequest, SdkError, ToolExecutionContext};

use crate::{
    glob::is_fs_glob_unsupported,
    glob_filter::escape_glob_literal,
    hashline::{
        compute_hashline_tag, format_hashline_ranges, format_hashline_window, format_raw_ranges,
        normalize_lf_no_bom,
    },
    image_read::{ImageBlobRecorder, sniff_image_dimensions},
    read_selector::{
        ParsedReadSelector, ResolvedReadSelector, format_conflicts_view, scan_conflict_blocks,
    },
    uri_resolver::{InternalUriResolver, ParsedInternalUri, ResolvedInternalContent},
};

/// Maximum candidate suffix matches surfaced when a missing path matches multiple workspace files.
const MAX_FUZZY_SUFFIX_CANDIDATES: u32 = 5;

/// Maximum entries scanned when using a local confined `SafeDir` fallback for suffix lookup.
const LOCAL_SUFFIX_WALK_ENTRIES: usize = 5_000;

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

pub(crate) async fn find_suffix_match_candidates(
    ctx: &ToolExecutionContext,
    root_handle: &ResourceHandleId,
    missing_path: &RelativeResourcePath,
    confined_roots: Option<&BTreeMap<ResourceHandleId, Arc<SafeDir>>>,
    epochs: (LeaseEpoch, PolicyEpoch, CapabilityEpoch),
) -> Result<Vec<String>, SdkError> {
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
            lease_epoch: epochs.0,
            policy_epoch: epochs.1,
            capability_epoch: epochs.2,
        })
        .await;

    let mut matches: Vec<String> = match broker_glob {
        Ok(resp) => resp
            .entries
            .into_iter()
            .filter(|entry| entry.kind == HostFsEntryKind::File)
            .map(|entry| entry.relative_path.as_str().to_owned())
            .filter(|path| path == suffix || path.ends_with(&suffix_slash))
            .collect(),
        Err(SdkError::StaleEpoch(msg)) => return Err(SdkError::StaleEpoch(msg)),
        Err(err) if is_fs_glob_unsupported(&err) => {
            let Some(safe_dir) = confined_roots.and_then(|map| map.get(root_handle)) else {
                return Ok(Vec::new());
            };
            let config = WalkConfig {
                max_depth: DEFAULT_WALK_MAX_DEPTH,
                max_entries: LOCAL_SUFFIX_WALK_ENTRIES,
                follow_symlinks: false,
                include_hidden: false,
                exclude_patterns: Vec::new(),
                respect_gitignore_names: true,
            };
            let Ok(report) = walk_confined(safe_dir, &config) else {
                return Ok(Vec::new());
            };
            report
                .entries
                .into_iter()
                .filter(|entry| entry.file_type == EntryKind::File)
                .map(|entry| entry.rel_path)
                .filter(|path| path == suffix || path.ends_with(&suffix_slash))
                .collect()
        }
        Err(_) => return Ok(Vec::new()),
    };

    matches.sort();
    matches.dedup();
    matches.truncate(MAX_FUZZY_SUFFIX_CANDIDATES as usize);
    Ok(matches)
}

pub(crate) async fn build_image_tool_output(
    relative_path: &RelativeResourcePath,
    mime: AllowedImageMime,
    raw_bytes: &[u8],
    total_size: u64,
    suffix_resolution: Option<&(String, String)>,
    recorder: Option<&ImageBlobRecorder>,
    ctx: &ToolExecutionContext,
) -> Result<ToolOutput, SdkError> {
    let media_type = mime.as_mime_str();
    let digest = ContentDigest::sha256_of(raw_bytes);
    let blob_ref = BlobRef::from_sha256_digest(&digest);

    if let Some(callback) = recorder {
        callback(&blob_ref, media_type, raw_bytes)?;
    }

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
            let mut details_json = serde_json::json!({
                "path": resource.display_path,
                "uri": parsed_uri.canonical_uri,
                "scheme": parsed_uri.scheme.as_str(),
                "media_type": resource.media_type.unwrap_or_else(|| "application/octet-stream".to_owned()),
                "format": "blocks",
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
            let lf_text = normalize_lf_no_bom(&raw_text);
            let tag = compute_hashline_tag(&lf_text);
            let total_lines = u32::try_from(lf_text.lines().count()).unwrap_or(u32::MAX);
            let resolved_selector = selector.resolve_tail(total_lines);

            let mut truncated = false;
            let format_label;
            let mut conflict_blocks_json: Option<Vec<serde_json::Value>> = None;

            let text = match resolved_selector {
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
                                })
                            })
                            .collect(),
                    );
                    let (rendered, _, cut) = format_conflicts_view(
                        &resource.display_path,
                        &tag,
                        &lf_text,
                        &blocks,
                        options.max_len,
                    );
                    truncated = cut;
                    rendered
                }
                ResolvedReadSelector::Lines { ranges, raw } => {
                    if raw || !options.wants_hashline {
                        format_label = "raw";
                        let (rendered, _, cut) =
                            format_raw_ranges(&lf_text, &ranges, options.max_len);
                        truncated = cut;
                        rendered
                    } else {
                        format_label = "hashline";
                        let window = format_hashline_ranges(
                            &resource.display_path,
                            &tag,
                            &lf_text,
                            &ranges,
                            options.max_len,
                        );
                        truncated = window.is_cut;
                        window.text
                    }
                }
                ResolvedReadSelector::Raw => {
                    format_label = "raw";
                    truncate_utf8_to_max_bytes(raw_text, options.max_len, &mut truncated)
                }
                ResolvedReadSelector::None => {
                    if options.wants_hashline {
                        format_label = "hashline";
                        let window = format_hashline_window(
                            &resource.display_path,
                            &tag,
                            &lf_text,
                            options.offset_line,
                            options.limit_lines,
                            options.max_len,
                        );
                        truncated = window.is_cut;
                        window.text
                    } else {
                        format_label = "raw";
                        truncate_utf8_to_max_bytes(raw_text, options.max_len, &mut truncated)
                    }
                }
            };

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
                "format": format_label,
                "file_hash": tag,
            });
            if let (Some(conflicts), Some(map)) =
                (conflict_blocks_json, details_json.as_object_mut())
            {
                map.insert(
                    "conflict_count".to_owned(),
                    serde_json::Value::Number(conflicts.len().into()),
                );
                map.insert("conflicts".to_owned(), serde_json::Value::Array(conflicts));
            }
            merge_metadata(&mut details_json, resource.metadata);

            Ok(ToolOutput {
                content_blocks: vec![ContentBlock::Text { text }],
                details_json,
                is_error: false,
                artifacts: Vec::new(),
            })
        }
    }
}

fn merge_metadata(target: &mut serde_json::Value, extra: serde_json::Value) {
    if let (Some(dst), serde_json::Value::Object(src)) = (target.as_object_mut(), extra) {
        for (key, value) in src {
            dst.entry(key).or_insert(value);
        }
    }
}
