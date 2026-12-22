//! The `read_file` tool.

use std::{string::FromUtf8Error, sync::Arc};

use async_trait::async_trait;
use base64::Engine as _;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ContentBlock, FsConstraints, MountMode, RelativeResourcePath,
    ResourceHandleId, SchedulingClass, SpeculationClass, ToolDescriptor, ToolInvocation,
    ToolOutput,
};
use oms_sdk::{HostFsReadRequest, SdkError, Tool, ToolExecutionContext};
use serde::Deserialize;

use crate::{
    DEFAULT_ROOT_HANDLE, extract_fencing_epochs,
    hashline::{compute_hashline_tag, format_hashline_window, normalize_lf_no_bom},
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
    root_handle: String,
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

/// Configurable read-only brokered file reading tool (`read_file`) supporting optional
/// hashline output (`[PATH#TAG]\n1:LINE...`) and a host read observer callback.
#[derive(Clone, Default)]
pub struct ObservableReadFileTool {
    default_hashline: bool,
    observer: Option<ReadFileObserver>,
}

impl ObservableReadFileTool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable or disable hashline `[PATH#TAG]\nN:LINE` formatting when callers omit `hashline`.
    pub fn with_default_hashline(mut self, enabled: bool) -> Self {
        self.default_hashline = enabled;
        self
    }

    /// Attach an observer invoked after every complete UTF-8 file read.
    pub fn with_observer(mut self, observer: ReadFileObserver) -> Self {
        self.observer = Some(observer);
        self
    }
}

#[expect(
    clippy::expect_used,
    reason = "DEFAULT_ROOT_HANDLE is a constant valid handle id"
)]
fn read_file_descriptor(default_hashline: bool) -> ToolDescriptor {
    let description = if default_hashline {
        "Read a bounded file relative to an authorized root handle via the OMS Host Capability Broker. Defaults to hashline format (`[PATH#TAG]\\n1:LINE...`) ready for the `edit` tool; pass `hashline: false` for raw text."
    } else {
        "Read a bounded file relative to an authorized root handle via the OMS Host Capability Broker. Pass `hashline: true` for `[PATH#TAG]\\n1:LINE...` numbered output."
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
                    "description": "Opaque host-authorized root directory handle."
                },
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Relative slash-separated file path beneath root_handle (no leading '/', no '..', no backslashes)."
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
            "required": ["root_handle", "path"]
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

async fn execute_read_file(
    invocation: ToolInvocation,
    ctx: ToolExecutionContext,
    default_hashline: bool,
    observer: Option<&ReadFileObserver>,
) -> Result<ToolOutput, SdkError> {
    if ctx.cancel.is_cancelled() {
        return Err(SdkError::Cancelled(
            "read_file cancelled before execution".into(),
        ));
    }

    let input: ReadFileInput =
        serde_json::from_value(invocation.arguments_json.clone()).map_err(|error| {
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

    let root_handle = ResourceHandleId::new(input.root_handle)?;
    let relative_path = RelativeResourcePath::parse(&input.path)?;
    if relative_path.is_root() {
        return Err(SdkError::InvalidArgument(
            "read_file requires a non-empty relative file path".into(),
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
    if input.hashline == Some(true) && offset > 0 {
        return Err(SdkError::InvalidArgument(
            "read_file cannot combine byte offset > 0 with hashline: true; use offset_line/limit_lines instead"
                .into(),
        ));
    }
    let wants_hashline = input
        .hashline
        .unwrap_or(default_hashline || input.offset_line.is_some() || input.limit_lines.is_some());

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

    // Hashline output needs the tag of the whole file.
    let needs_whole_file = wants_hashline && offset == 0;
    let must_be_hashline =
        input.hashline == Some(true) || input.offset_line.is_some() || input.limit_lines.is_some();
    let max_len = max_bytes as usize;

    let mut raw_bytes = Vec::new();
    let mut truncated;
    let total_size;
    loop {
        let chunk_cap = if needs_whole_file {
            let remaining = MAX_HASHLINE_FILE_BYTES.saturating_sub(raw_bytes.len());
            u32::try_from(remaining.saturating_add(1).min(MAX_READ_BYTES_CAP as usize))
                .unwrap_or(MAX_READ_BYTES_CAP)
        } else {
            max_bytes
        };
        let resp = ctx
            .host_caps
            .fs_read(HostFsReadRequest {
                root_handle: root_handle.clone(),
                relative_path: relative_path.clone(),
                offset: offset.saturating_add(raw_bytes.len() as u64),
                max_bytes: chunk_cap,
                lease_epoch,
                policy_epoch,
                capability_epoch,
            })
            .await?;
        let is_empty_chunk = resp.content.is_empty();
        raw_bytes.extend_from_slice(&resp.content);

        if !needs_whole_file {
            truncated = !resp.eof;
            total_size = resp.total_size;
            break;
        }
        let exceeds_limit = usize::try_from(resp.total_size)
            .map_or(true, |total| total > MAX_HASHLINE_FILE_BYTES)
            || raw_bytes.len() > MAX_HASHLINE_FILE_BYTES;
        if exceeds_limit {
            if must_be_hashline {
                return Err(SdkError::InvalidArgument(format!(
                    "file `{}` ({} bytes) exceeds maximum hashline read size ({MAX_HASHLINE_FILE_BYTES} bytes); pass `hashline: false` with byte `offset`/`max_bytes` to inspect raw chunks",
                    relative_path.as_str(),
                    resp.total_size
                )));
            }
            raw_bytes.truncate(max_len);
        }
        if exceeds_limit || resp.eof || is_empty_chunk {
            truncated = (raw_bytes.len() as u64) < resp.total_size;
            total_size = resp.total_size;
            break;
        }
    }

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

    ctx.progress
        .emit(
            format!("read {bytes_read} bytes from {}", relative_path.as_str()),
            Some(bytes_read),
            Some(total_size),
        )
        .await?;

    let full_utf8 = encoding == "utf-8" && offset == 0 && !truncated;
    let mut file_hash_opt: Option<String> = None;
    let mut format_label = "raw";

    let text = if full_utf8 {
        let lf_text = normalize_lf_no_bom(&raw_text);
        let tag = compute_hashline_tag(&lf_text);
        file_hash_opt = Some(tag.clone());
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
            if let Some(obs) = observer {
                obs(
                    relative_path.as_str(),
                    &lf_text,
                    window.displayed.as_deref(),
                );
            }
            window.text
        } else {
            if let Some(obs) = observer {
                obs(relative_path.as_str(), &lf_text, None);
            }
            raw_text
        }
    } else {
        raw_text
    };

    let mut details_json = serde_json::json!({
        "path": relative_path.as_str(),
        "bytes_read": bytes_read,
        "truncated": truncated,
        "total_size_bytes": total_size,
        "encoding": encoding,
        "offset": offset,
        "format": format_label,
    });
    if let (Some(tag), Some(map)) = (file_hash_opt, details_json.as_object_mut()) {
        map.insert("file_hash".to_owned(), serde_json::Value::String(tag));
    }

    Ok(ToolOutput {
        content_blocks: vec![ContentBlock::Text { text }],
        details_json,
        is_error: false,
        artifacts: Vec::new(),
    })
}

/// The text of `bytes`, or the bytes if they are not UTF-8.
///
/// If more of the file follows, the last character can be incomplete. It is left out, so that the
/// next read can start with it.
fn decode_utf8(bytes: Vec<u8>, more_follows: bool) -> Result<String, Vec<u8>> {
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

#[async_trait]
impl Tool for ReadFileTool {
    fn descriptor(&self) -> ToolDescriptor {
        read_file_descriptor(false)
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        execute_read_file(invocation, ctx, false, None).await
    }
}

#[async_trait]
impl Tool for ObservableReadFileTool {
    fn descriptor(&self) -> ToolDescriptor {
        read_file_descriptor(self.default_hashline)
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        execute_read_file(
            invocation,
            ctx,
            self.default_hashline,
            self.observer.as_ref(),
        )
        .await
    }
}
