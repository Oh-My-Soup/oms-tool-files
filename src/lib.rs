//! `oms-tool-files` — Confined read-only RPC filesystem tool (`read_file`, `list_dir`)
//! for OMS v2 (RFC-0001 v5, Phase 1C, Scenarios 7 & 9).
//!
//! # Security Architecture
//! - `#![forbid(unsafe_code)]`
//! - Never opens workspace files directly: all filesystem access goes strictly through
//!   [`oms_sdk::HostCapProxy`] mid-invocation `HostCall` callbacks (`fs_read` / `fs_list`).
//! - Lexically validates every relative path via [`oms_contracts::RelativeResourcePath::parse`]
//!   and forwards fencing epochs (`lease_epoch`, `policy_epoch`, `capability_epoch`) from
//!   the invocation's [`oms_contracts::AuthorizationBinding`] to the host capability broker.
//! - Designed to run under `oms-confinement` with zero direct filesystem visibility
//!   (`read_only_paths = []`, `allow_network = false`, `allow_subprocess = false`).

#![forbid(unsafe_code)]

use std::{fmt::Write as _, sync::Arc};

use async_trait::async_trait;
use base64::Engine as _;
use oms_contracts::{
    ApprovalSeverity, CapabilityEpoch, CapabilitySpec, ConflictFootprint, ContentBlock,
    ContractSlot, FsConstraints, LeaseEpoch, MountMode, PolicyEpoch, RelativeResourcePath,
    ResourceHandleId, SchedulingClass, SpeculationClass, ToolDescriptor, ToolInvocation,
    ToolOutput, TrustClass,
};
use oms_sdk::{
    HostFsListRequest, HostFsReadRequest, RpcToolServer, SdkError, Tool, ToolExecutionContext,
    default_handshake_info,
};
use oms_wire::{WireLimits, proto::HandshakeInfo};
use serde::Deserialize;

/// Callback invoked after a full UTF-8 file read so host runtimes (e.g. `oms-next`)
/// can synchronize read tags and displayed line provenance with `oms-tool-edit`
/// without coupling the two tool crates.
///
/// Arguments: `(relative_path, full_lf_text, displayed_1based_lines_or_none_for_all)`.
pub type ReadFileObserver = Arc<dyn Fn(&str, &str, Option<&[u32]>) + Send + Sync>;

/// Canonical OMS module identifier advertised in `oms-module.toml` and RPC `Hello`.
pub const MODULE_ID: &str = "oms/tool-files";

/// Canonical OMS publisher identifier advertised in `oms-module.toml`.
pub const PUBLISHER_ID: &str = "oms-dev";

/// Semantic package version of `oms-tool-files`.
pub const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default placeholder root handle advertised in static tool descriptors and manifest.
pub const DEFAULT_ROOT_HANDLE: &str = "workspace-root";

/// Default byte cap for `read_file` when `max_bytes` is omitted (256 KiB).
pub const DEFAULT_MAX_READ_BYTES: u32 = 256 * 1024;

/// Hard upper bound for a single raw `read_file` chunk (512 KiB, safely below 1 MiB wire frame cap
/// even after base64/JSON encoding).
pub const MAX_READ_BYTES_CAP: u32 = 512 * 1024;

/// Maximum full-file size supported for chunked hashline reads (4 MiB, matching `oms-tool-edit`).
pub const MAX_HASHLINE_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Default maximum directory entries returned by `list_dir` when `max_entries` is omitted.
pub const DEFAULT_MAX_LIST_ENTRIES: u32 = 256;

/// Hard upper bound on directory entries returned by a single `list_dir` invocation.
pub const MAX_LIST_ENTRIES_CAP: u32 = 4096;

/// Embedded `oms-module.toml` manifest for this tool module.
pub fn module_manifest_toml() -> &'static str {
    include_str!("../oms-module.toml")
}

/// Build the RPC [`HandshakeInfo`] advertised by `oms-tool-files`.
pub fn handshake_info(limits: &WireLimits) -> HandshakeInfo {
    default_handshake_info(
        MODULE_ID,
        MODULE_VERSION,
        TrustClass::ConfinedNative,
        &[ContractSlot::Tool],
        limits,
    )
}

/// Build a ready-to-serve [`RpcToolServer`] hosting `read_file` and `list_dir`.
pub fn build_rpc_server() -> RpcToolServer {
    let limits = WireLimits::default();
    RpcToolServer::new(handshake_info(&limits))
        .with_limits(limits)
        .with_tool(Arc::new(ReadFileTool))
        .with_tool(Arc::new(ListDirTool))
}

/// Both tools read the workspace, so a later call of the batch that writes to it waits for them.
#[expect(
    clippy::expect_used,
    reason = "DEFAULT_ROOT_HANDLE is a constant valid handle id"
)]
fn workspace_read() -> ConflictFootprint {
    ConflictFootprint {
        read_resources: vec![
            ResourceHandleId::new(DEFAULT_ROOT_HANDLE).expect("static root handle must be valid"),
        ],
        ..ConflictFootprint::default()
    }
}

fn extract_fencing_epochs(
    invocation: &ToolInvocation,
) -> (LeaseEpoch, PolicyEpoch, CapabilityEpoch) {
    match &invocation.binding {
        Some(binding) => (
            binding.lease_epoch,
            binding.policy_epoch,
            binding.capability_epoch,
        ),
        None => (
            LeaseEpoch::initial(),
            PolicyEpoch::initial(),
            CapabilityEpoch::initial(),
        ),
    }
}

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

    let (raw_bytes, total_size, truncated) = if wants_hashline && offset == 0 {
        let mut all = Vec::new();
        let mut cur_offset = 0_u64;
        let reported_total = loop {
            let remaining = MAX_HASHLINE_FILE_BYTES.saturating_sub(all.len());
            let chunk_cap =
                u32::try_from(remaining.saturating_add(1).min(MAX_READ_BYTES_CAP as usize))
                    .unwrap_or(MAX_READ_BYTES_CAP);
            let resp = ctx
                .host_caps
                .fs_read(HostFsReadRequest {
                    root_handle: root_handle.clone(),
                    relative_path: relative_path.clone(),
                    offset: cur_offset,
                    max_bytes: chunk_cap,
                    lease_epoch,
                    policy_epoch,
                    capability_epoch,
                })
                .await?;
            let reported_total = resp.total_size;
            let exceeds_limit = usize::try_from(reported_total)
                .map_or(true, |total| total > MAX_HASHLINE_FILE_BYTES)
                || all.len().saturating_add(resp.content.len()) > MAX_HASHLINE_FILE_BYTES;
            if exceeds_limit {
                if input.hashline == Some(true)
                    || input.offset_line.is_some()
                    || input.limit_lines.is_some()
                {
                    return Err(SdkError::InvalidArgument(format!(
                        "file `{}` ({reported_total} bytes) exceeds maximum hashline read size ({MAX_HASHLINE_FILE_BYTES} bytes); pass `hashline: false` with byte `offset`/`max_bytes` to inspect raw chunks",
                        relative_path.as_str()
                    )));
                }
                all.truncate(max_bytes as usize);
                break reported_total;
            }
            let chunk_len = resp.content.len();
            all.extend_from_slice(&resp.content);
            cur_offset = cur_offset.saturating_add(chunk_len as u64);
            if resp.eof || chunk_len == 0 {
                break reported_total;
            }
        };
        let trunc = (all.len() as u64) < reported_total;
        (all, reported_total, trunc)
    } else {
        let resp = ctx
            .host_caps
            .fs_read(HostFsReadRequest {
                root_handle,
                relative_path: relative_path.clone(),
                offset,
                max_bytes,
                lease_epoch,
                policy_epoch,
                capability_epoch,
            })
            .await?;
        let trunc = !resp.eof;
        (resp.content, resp.total_size, trunc)
    };

    let bytes_read = raw_bytes.len() as u64;

    ctx.progress
        .emit(
            format!("read {bytes_read} bytes from {}", relative_path.as_str()),
            Some(bytes_read),
            Some(total_size),
        )
        .await?;

    let (raw_text, encoding) = match String::from_utf8(raw_bytes) {
        Ok(utf8) => (utf8, "utf-8"),
        Err(err) => {
            let raw = err.into_bytes();
            let encoded = base64::engine::general_purpose::STANDARD.encode(raw);
            (encoded, "base64")
        }
    };

    let full_utf8 = encoding == "utf-8" && offset == 0 && !truncated;
    let mut file_hash_opt: Option<String> = None;
    let mut format_label = "raw";

    let text = if full_utf8 {
        let lf_text = normalize_lf_no_bom(&raw_text);
        let tag = compute_hashline_tag(&lf_text);
        file_hash_opt = Some(tag.clone());
        if wants_hashline {
            format_label = "hashline";
            let (formatted, displayed) = format_hashline_window(
                relative_path.as_str(),
                &tag,
                &lf_text,
                input.offset_line,
                input.limit_lines,
            );
            if let Some(obs) = observer {
                obs(relative_path.as_str(), &lf_text, displayed.as_deref());
            }
            formatted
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

fn normalize_lf_no_bom(raw: &str) -> String {
    let stripped = raw.strip_prefix('\u{FEFF}').unwrap_or(raw);
    if !stripped.contains('\r') {
        return stripped.to_owned();
    }
    let mut out = String::with_capacity(stripped.len());
    let mut chars = stripped.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                let _ = chars.next();
            }
            out.push('\n');
        } else {
            out.push(ch);
        }
    }
    out
}

/// Compute the uppercase 4-hex XXH32 hashline content tag matching `oms-tool-edit::file_hash`.
pub fn compute_hashline_tag(lf_text: &str) -> String {
    const PRIME1: u32 = 0x9E37_79B1;
    const PRIME2: u32 = 0x85EB_CA77;
    const PRIME3: u32 = 0xC2B2_AE3D;
    const PRIME4: u32 = 0x27D4_EB2F;
    const PRIME5: u32 = 0x1656_67B1;

    struct Xxh32 {
        total_len: u64,
        acc1: u32,
        acc2: u32,
        acc3: u32,
        acc4: u32,
        mem: [u8; 16],
        mem_size: usize,
    }

    impl Xxh32 {
        const fn new() -> Self {
            Self {
                total_len: 0,
                acc1: PRIME1.wrapping_add(PRIME2),
                acc2: PRIME2,
                acc3: 0,
                acc4: 0_u32.wrapping_sub(PRIME1),
                mem: [0; 16],
                mem_size: 0,
            }
        }

        const fn round(acc: u32, lane: u32) -> u32 {
            acc.wrapping_add(lane.wrapping_mul(PRIME2))
                .rotate_left(13)
                .wrapping_mul(PRIME1)
        }

        const fn stripe(&mut self, block: &[u8; 16]) {
            self.acc1 = Self::round(
                self.acc1,
                u32::from_le_bytes([block[0], block[1], block[2], block[3]]),
            );
            self.acc2 = Self::round(
                self.acc2,
                u32::from_le_bytes([block[4], block[5], block[6], block[7]]),
            );
            self.acc3 = Self::round(
                self.acc3,
                u32::from_le_bytes([block[8], block[9], block[10], block[11]]),
            );
            self.acc4 = Self::round(
                self.acc4,
                u32::from_le_bytes([block[12], block[13], block[14], block[15]]),
            );
        }

        fn update(&mut self, mut data: &[u8]) {
            if data.is_empty() {
                return;
            }
            self.total_len = self.total_len.wrapping_add(data.len() as u64);
            if self.mem_size > 0 {
                let need = 16 - self.mem_size;
                if data.len() < need {
                    if let Some(dst) = self.mem.get_mut(self.mem_size..self.mem_size + data.len()) {
                        dst.copy_from_slice(data);
                    }
                    self.mem_size += data.len();
                    return;
                }
                if let (Some(dst), Some(head)) =
                    (self.mem.get_mut(self.mem_size..16), data.get(..need))
                {
                    dst.copy_from_slice(head);
                }
                let block = self.mem;
                self.stripe(&block);
                self.mem_size = 0;
                data = data.get(need..).unwrap_or(&[]);
            }
            while let Some((chunk, rest)) = data.split_first_chunk::<16>() {
                self.stripe(chunk);
                data = rest;
            }
            if !data.is_empty() {
                if let Some(dst) = self.mem.get_mut(..data.len()) {
                    dst.copy_from_slice(data);
                }
                self.mem_size = data.len();
            }
        }

        fn digest(&self) -> u32 {
            let mut hash = if self.total_len >= 16 {
                self.acc1
                    .rotate_left(1)
                    .wrapping_add(self.acc2.rotate_left(7))
                    .wrapping_add(self.acc3.rotate_left(12))
                    .wrapping_add(self.acc4.rotate_left(18))
            } else {
                PRIME5
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "XXH32 specification explicitly adds total_len mod 2^32"
            )]
            {
                hash = hash.wrapping_add(self.total_len as u32);
            }
            let mut tail = self.mem.get(..self.mem_size).unwrap_or(&[]);
            while let Some((lane_bytes, rest)) = tail.split_first_chunk::<4>() {
                let lane = u32::from_le_bytes(*lane_bytes);
                hash = hash
                    .wrapping_add(lane.wrapping_mul(PRIME3))
                    .rotate_left(17)
                    .wrapping_mul(PRIME4);
                tail = rest;
            }
            for &byte in tail {
                hash = hash
                    .wrapping_add(u32::from(byte).wrapping_mul(PRIME5))
                    .rotate_left(11)
                    .wrapping_mul(PRIME1);
            }
            hash ^= hash >> 15;
            hash = hash.wrapping_mul(PRIME2);
            hash ^= hash >> 13;
            hash = hash.wrapping_mul(PRIME3);
            hash ^= hash >> 16;
            hash
        }
    }

    let bytes = lf_text.as_bytes();
    let mut hasher = Xxh32::new();
    let mut run_start = 0_usize;
    let mut line_start = 0_usize;
    for segment in lf_text.split_inclusive('\n') {
        let line = segment.strip_suffix('\n').unwrap_or(segment);
        let kept = line.trim_end_matches([' ', '\t', '\r']).len();
        if kept < line.len() {
            if let Some(slice) = bytes.get(run_start..line_start + kept) {
                hasher.update(slice);
            }
            run_start = line_start + line.len();
        }
        line_start += segment.len();
    }
    if let Some(rest) = bytes.get(run_start..) {
        hasher.update(rest);
    }
    format!("{:04X}", hasher.digest() & 0xffff)
}

fn format_hashline_window(
    path: &str,
    tag: &str,
    lf_text: &str,
    offset_line: Option<u32>,
    limit_lines: Option<u32>,
) -> (String, Option<Vec<u32>>) {
    let header = if path
        .chars()
        .any(|ch| ch.is_whitespace() || ch == '#' || ch == ']' || ch == '"')
    {
        let escaped = path.replace('\\', "\\\\").replace('"', "\\\"");
        format!("[\"{escaped}\"#{tag}]")
    } else {
        format!("[{path}#{tag}]")
    };

    if lf_text.is_empty() {
        return (header, Some(Vec::new()));
    }

    let mut lines: Vec<&str> = lf_text.split('\n').collect();
    if lf_text.ends_with('\n') {
        let _ = lines.pop();
    }
    let total = lines.len();
    let start_idx = offset_line.unwrap_or(1).saturating_sub(1) as usize;
    let end_idx = match limit_lines {
        Some(limit) => start_idx.saturating_add(limit as usize).min(total),
        None => total,
    };

    let windowed = start_idx > 0 || end_idx < total;
    let mut out = header;
    let mut shown = Vec::new();
    if start_idx > 0 && start_idx < total {
        out.push_str("\n…");
    }
    for (idx, line) in lines
        .iter()
        .enumerate()
        .skip(start_idx)
        .take(end_idx.saturating_sub(start_idx))
    {
        let line_no = u32::try_from(idx + 1).unwrap_or(u32::MAX);
        #[expect(
            clippy::let_underscore_must_use,
            reason = "writing into a String is infallible"
        )]
        let _ = write!(out, "\n{line_no}:{line}");
        if windowed {
            shown.push(line_no);
        }
    }
    if end_idx < total {
        out.push_str("\n…");
    }
    (out, windowed.then_some(shown))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ListDirInput {
    root_handle: String,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    max_entries: Option<u32>,
}

/// Read-only brokered directory listing tool (`list_dir`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ListDirTool;

#[async_trait]
impl Tool for ListDirTool {
    #[expect(
        clippy::expect_used,
        reason = "DEFAULT_ROOT_HANDLE is a constant valid handle id"
    )]
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: "list_dir".to_owned(),
            description: "List directory entries relative to an authorized root handle via the OMS Host Capability Broker."
                .to_owned(),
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
                        "description": "Optional relative slash-separated directory path beneath root_handle (omit or empty string for root)."
                    },
                    "max_entries": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_LIST_ENTRIES_CAP,
                        "description": "Optional maximum number of entries to return (defaults to 256, capped at 4096)."
                    }
                },
                "required": ["root_handle"]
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
                    max_read_bytes: None,
                    allow_list_dir: true,
                    allow_subdirectories: true,
                    allowed_extensions: Vec::new(),
                },
            }],
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "list_dir cancelled before execution".into(),
            ));
        }

        let input: ListDirInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid list_dir arguments: {error}"))
            })?;

        let root_handle = ResourceHandleId::new(input.root_handle)?;
        let relative_path = match input.path {
            None => RelativeResourcePath::root(),
            Some(raw) => RelativeResourcePath::parse(&raw)?,
        };

        let max_entries = match input.max_entries {
            None => DEFAULT_MAX_LIST_ENTRIES,
            Some(0) => {
                return Err(SdkError::InvalidArgument(
                    "list_dir max_entries must be >= 1".into(),
                ));
            }
            Some(n) => n.min(MAX_LIST_ENTRIES_CAP),
        };

        let (lease_epoch, policy_epoch, capability_epoch) = extract_fencing_epochs(&invocation);
        let display_path = if relative_path.is_root() {
            "."
        } else {
            relative_path.as_str()
        };

        ctx.progress
            .emit(
                format!("listing directory {display_path} via host capability broker"),
                None,
                None,
            )
            .await?;

        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "list_dir cancelled before broker host call".into(),
            ));
        }

        let resp = ctx
            .host_caps
            .fs_list(HostFsListRequest {
                root_handle,
                relative_path: relative_path.clone(),
                max_entries,
                lease_epoch,
                policy_epoch,
                capability_epoch,
            })
            .await?;

        let entry_count = resp.entries.len() as u64;
        ctx.progress
            .emit(
                format!("listed {entry_count} entries in {display_path}"),
                Some(entry_count),
                None,
            )
            .await?;

        let text = resp
            .entries
            .iter()
            .map(|entry| {
                if entry.is_dir {
                    format!("{}/", entry.name)
                } else {
                    format!("{} ({} bytes)", entry.name, entry.byte_size)
                }
            })
            .collect::<Vec<_>>()
            .join("\n");

        let entries_json: Vec<serde_json::Value> = resp
            .entries
            .iter()
            .map(|entry| {
                serde_json::json!({
                    "name": entry.name,
                    "is_dir": entry.is_dir,
                    "byte_size": entry.byte_size,
                })
            })
            .collect();

        let details_json = serde_json::json!({
            "path": relative_path.as_str(),
            "entry_count": resp.entries.len(),
            "truncated": resp.truncated,
            "entries": entries_json,
        });

        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Mutex};

    use oms_contracts::{
        ArtifactDigest, AuthorizationBinding, BranchId, ContentDigest, LogicalCallId, ModuleId,
        ModuleManifest, ModuleTransport, PublisherId, SessionId, ToolProgressUpdate, TurnId,
    };
    use oms_sdk::{
        CancelSignal, HostCapProxy, HostFsDirEntry, HostFsListResponse, HostFsReadResponse,
        ProgressReporter, ProgressSink,
    };

    use super::*;

    struct RecordingProgressSink {
        updates: Mutex<Vec<ToolProgressUpdate>>,
    }

    impl RecordingProgressSink {
        fn new() -> Self {
            Self {
                updates: Mutex::new(Vec::new()),
            }
        }

        fn snapshot(&self) -> Vec<ToolProgressUpdate> {
            self.updates.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl ProgressSink for RecordingProgressSink {
        async fn report(
            &self,
            update: ToolProgressUpdate,
            _chunk: Vec<u8>,
        ) -> Result<(), SdkError> {
            self.updates.lock().unwrap().push(update);
            Ok(())
        }
    }

    struct MockHostProxy {
        allowed_root: ResourceHandleId,
        expected_lease: LeaseEpoch,
        files: BTreeMap<String, Vec<u8>>,
    }

    impl MockHostProxy {
        fn new() -> Self {
            let mut files = BTreeMap::new();
            files.insert("hello.txt".to_owned(), b"Hello, OMS v2!\n".to_vec());
            files.insert("bin/data.bin".to_owned(), vec![0xff, 0x00, 0xfe, 0x42]);
            Self {
                allowed_root: ResourceHandleId::new("workspace-root").unwrap(),
                expected_lease: LeaseEpoch::new(5),
                files,
            }
        }
    }

    #[async_trait]
    impl HostCapProxy for MockHostProxy {
        async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
            if req.root_handle != self.allowed_root {
                return Err(SdkError::CapabilityDenied("unauthorized root".into()));
            }
            if req.lease_epoch != self.expected_lease {
                return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
            }
            let Some(bytes) = self.files.get(req.relative_path.as_str()) else {
                return Err(SdkError::NotFound(req.relative_path.as_str().to_owned()));
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "test mock; offsets are tiny literals"
            )]
            let start = (req.offset as usize).min(bytes.len());
            let end = start
                .saturating_add(req.max_bytes as usize)
                .min(bytes.len());
            Ok(HostFsReadResponse {
                content: bytes[start..end].to_vec(),
                eof: end == bytes.len(),
                total_size: bytes.len() as u64,
            })
        }

        async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
            if req.root_handle != self.allowed_root {
                return Err(SdkError::CapabilityDenied("unauthorized root".into()));
            }
            if req.lease_epoch != self.expected_lease {
                return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
            }
            let entries = vec![
                HostFsDirEntry {
                    name: "bin".to_owned(),
                    is_dir: true,
                    byte_size: 0,
                },
                HostFsDirEntry {
                    name: "hello.txt".to_owned(),
                    is_dir: false,
                    byte_size: 15,
                },
            ];
            let max = req.max_entries as usize;
            let truncated = entries.len() > max;
            Ok(HostFsListResponse {
                entries: entries.into_iter().take(max).collect(),
                truncated,
            })
        }
    }

    fn make_invocation(
        tool_id: &str,
        arguments_json: serde_json::Value,
        lease_epoch: u64,
    ) -> ToolInvocation {
        ToolInvocation {
            logical_call_id: LogicalCallId::new(1),
            tool_id: tool_id.to_owned(),
            arguments_json,
            session_id: SessionId::initial(),
            branch_id: BranchId::initial(),
            turn_id: TurnId::initial(),
            binding: Some(AuthorizationBinding {
                module_digest: ArtifactDigest::sha256_of(b"oms-tool-files"),
                tool_id: tool_id.to_owned(),
                finalized_op_digest: ContentDigest::sha256_of(b"op"),
                resolved_resource_ids: vec![ResourceHandleId::new("workspace-root").unwrap()],
                logical_call_id: LogicalCallId::new(1),
                session_id: SessionId::initial(),
                branch_id: BranchId::initial(),
                lease_epoch: LeaseEpoch::new(lease_epoch),
                policy_epoch: PolicyEpoch::initial(),
                capability_epoch: CapabilityEpoch::initial(),
            }),
            granted_capabilities: Vec::new(),
        }
    }

    #[test]
    fn manifest_parses_and_validates() {
        let manifest = ModuleManifest::from_toml_str(module_manifest_toml())
            .expect("oms-module.toml must parse and validate");
        assert_eq!(manifest.module_id, ModuleId::new("oms/tool-files").unwrap());
        assert_eq!(manifest.publisher_id, PublisherId::new("oms-dev").unwrap());
        assert_eq!(
            manifest.module_package_version,
            semver::Version::new(0, 1, 0)
        );
        assert_eq!(manifest.trust_class, TrustClass::ConfinedNative);
        assert_eq!(manifest.transport, ModuleTransport::NativeRpcStdio);
        assert_eq!(manifest.interfaces.len(), 1);
        let iface = &manifest.interfaces[0];
        assert_eq!(iface.slot, ContractSlot::Tool);
        assert!(iface.version_range.matches(&semver::Version::new(0, 1, 0)));
        assert_eq!(iface.capabilities.len(), 1);
        match &iface.capabilities[0] {
            CapabilitySpec::FsRead {
                root_handle,
                constraints,
                ..
            } => {
                assert_eq!(root_handle.as_str(), "workspace-root");
                assert!(constraints.allow_list_dir);
                assert!(constraints.allow_subdirectories);
                assert_eq!(constraints.max_read_bytes, Some(524_288));
            }
            other => panic!("expected FsRead capability, got {other:?}"),
        }

        let roundtrip = manifest.to_toml_string().expect("serialize manifest");
        let reparsed = ModuleManifest::from_toml_str(&roundtrip).expect("reparse manifest");
        assert_eq!(manifest, reparsed);
    }

    #[tokio::test]
    async fn read_file_utf8_base64_and_truncation() {
        let proxy = Arc::new(MockHostProxy::new());
        let sink = Arc::new(RecordingProgressSink::new());

        // 1. UTF-8 read
        let ctx = ToolExecutionContext {
            host_caps: proxy.clone(),
            progress: ProgressReporter::new(LogicalCallId::new(1), sink.clone()),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let out = ReadFileTool
            .execute(
                make_invocation(
                    "read_file",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "path": "hello.txt"
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect("utf-8 read_file must succeed");

        assert!(!out.is_error);
        assert_eq!(
            out.content_blocks,
            vec![ContentBlock::Text {
                text: "Hello, OMS v2!\n".to_owned()
            }]
        );
        assert_eq!(out.details_json["path"], "hello.txt");
        assert_eq!(out.details_json["bytes_read"], 15);
        assert_eq!(out.details_json["truncated"], false);
        assert_eq!(out.details_json["total_size_bytes"], 15);
        assert_eq!(out.details_json["encoding"], "utf-8");
        assert!(sink.snapshot().len() >= 2, "must emit progress updates");

        // 2. Truncated UTF-8 read
        let ctx = ToolExecutionContext {
            host_caps: proxy.clone(),
            progress: ProgressReporter::noop(LogicalCallId::new(2)),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let out_trunc = ReadFileTool
            .execute(
                make_invocation(
                    "read_file",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "path": "hello.txt",
                        "max_bytes": 5
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect("truncated read must succeed");
        assert_eq!(
            out_trunc.content_blocks,
            vec![ContentBlock::Text {
                text: "Hello".to_owned()
            }]
        );
        assert_eq!(out_trunc.details_json["bytes_read"], 5);
        assert_eq!(out_trunc.details_json["truncated"], true);
        assert_eq!(out_trunc.details_json["total_size_bytes"], 15);

        // 3. Binary (non-UTF-8) -> base64 fallback
        let ctx = ToolExecutionContext {
            host_caps: proxy,
            progress: ProgressReporter::noop(LogicalCallId::new(3)),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let out_bin = ReadFileTool
            .execute(
                make_invocation(
                    "read_file",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "path": "bin/data.bin"
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect("binary read must succeed with base64");
        assert_eq!(out_bin.details_json["encoding"], "base64");
        assert_eq!(out_bin.details_json["bytes_read"], 4);
        assert_eq!(
            out_bin.content_blocks,
            vec![ContentBlock::Text {
                text: base64::engine::general_purpose::STANDARD.encode([0xff, 0x00, 0xfe, 0x42])
            }]
        );
    }

    #[tokio::test]
    async fn read_file_and_list_dir_reject_traversal_and_invalid_args() {
        let proxy = Arc::new(MockHostProxy::new());

        for bad_path in ["../secret.txt", "/etc/passwd", "a/../b", "a\\b", ""] {
            let ctx = ToolExecutionContext {
                host_caps: proxy.clone(),
                progress: ProgressReporter::noop(LogicalCallId::new(1)),
                cancel: CancelSignal::never(),
                earlier_settled: oms_sdk::EarlierSettled::default(),
            };
            let err = ReadFileTool
                .execute(
                    make_invocation(
                        "read_file",
                        serde_json::json!({
                            "root_handle": "workspace-root",
                            "path": bad_path
                        }),
                        5,
                    ),
                    ctx,
                )
                .await
                .expect_err("invalid path must fail");
            assert!(
                matches!(err, SdkError::Contract(_) | SdkError::InvalidArgument(_)),
                "unexpected error for {bad_path:?}: {err:?}"
            );
        }

        // list_dir accepts omitted path and empty string, rejects traversal
        let ctx = ToolExecutionContext {
            host_caps: proxy.clone(),
            progress: ProgressReporter::noop(LogicalCallId::new(2)),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let listed = ListDirTool
            .execute(
                make_invocation(
                    "list_dir",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "max_entries": 1
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect("list_dir on root must succeed");
        assert_eq!(listed.details_json["entry_count"], 1);
        assert_eq!(listed.details_json["truncated"], true);

        let ctx = ToolExecutionContext {
            host_caps: proxy,
            progress: ProgressReporter::noop(LogicalCallId::new(3)),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let err = ListDirTool
            .execute(
                make_invocation(
                    "list_dir",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "path": "../secret"
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect_err("list_dir traversal must fail");
        assert!(matches!(err, SdkError::Contract(_)));
    }

    #[test]
    fn both_tools_tell_that_they_read_the_workspace() {
        for descriptor in [
            ReadFileTool.descriptor(),
            ObservableReadFileTool::new().descriptor(),
            ListDirTool.descriptor(),
        ] {
            let footprint = descriptor.conflict_footprint.unwrap();
            assert_eq!(footprint.read_resources[0].as_str(), DEFAULT_ROOT_HANDLE);
            assert_eq!(footprint.write_resources, []);
        }
    }

    #[tokio::test]
    async fn read_file_hashline_mode_windowing_and_observer() {
        let mut proxy = MockHostProxy::new();
        proxy.files.insert(
            "multi.txt".to_owned(),
            b"\xEF\xBB\xBFline1\r\nline2\r\nline3\r\nline4\r\n".to_vec(),
        );
        let proxy = Arc::new(proxy);

        let observed = Arc::new(Mutex::new(Vec::<(String, String, Option<Vec<u32>>)>::new()));
        let obs_clone = Arc::clone(&observed);
        let tool = ObservableReadFileTool::new()
            .with_default_hashline(true)
            .with_observer(Arc::new(move |path, text, lines| {
                obs_clone.lock().unwrap().push((
                    path.to_owned(),
                    text.to_owned(),
                    lines.map(<[u32]>::to_vec),
                ));
            }));

        let expected_tag = compute_hashline_tag("line1\nline2\nline3\nline4\n");
        let ctx = ToolExecutionContext {
            host_caps: proxy,
            progress: ProgressReporter::noop(LogicalCallId::new(1)),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let out = tool
            .execute(
                make_invocation(
                    "read_file",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "path": "multi.txt",
                        "offset_line": 2,
                        "limit_lines": 2
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect("hashline windowed read must succeed");

        assert_eq!(out.details_json["format"], "hashline");
        assert_eq!(out.details_json["file_hash"], expected_tag);
        assert_eq!(
            out.content_blocks,
            vec![ContentBlock::Text {
                text: format!("[multi.txt#{expected_tag}]\n…\n2:line2\n3:line3\n…")
            }]
        );

        let snaps = observed.lock().unwrap();
        assert_eq!(snaps.len(), 1);
        assert_eq!(snaps[0].0, "multi.txt");
        assert_eq!(snaps[0].1, "line1\nline2\nline3\nline4\n");
        assert_eq!(snaps[0].2, Some(vec![2, 3]));
    }

    #[tokio::test]
    async fn read_file_hashline_streams_files_larger_than_single_chunk_cap() {
        let mut big = String::new();
        for idx in 1..=10_000 {
            writeln!(
                big,
                "line_{idx:05}_padding_padding_padding_padding_padding_padding_padding_end"
            )
            .unwrap();
        }
        assert!(big.len() > MAX_READ_BYTES_CAP as usize);
        assert!(big.len() < MAX_HASHLINE_FILE_BYTES);

        let expected_tag = compute_hashline_tag(&big);
        let mut proxy = MockHostProxy::new();
        proxy.files.insert("big.txt".to_owned(), big.into_bytes());
        let proxy = Arc::new(proxy);

        let tool = ObservableReadFileTool::new().with_default_hashline(true);
        let ctx = ToolExecutionContext {
            host_caps: proxy,
            progress: ProgressReporter::noop(LogicalCallId::new(1)),
            cancel: CancelSignal::never(),
            earlier_settled: oms_sdk::EarlierSettled::default(),
        };
        let out = tool
            .execute(
                make_invocation(
                    "read_file",
                    serde_json::json!({
                        "root_handle": "workspace-root",
                        "path": "big.txt",
                        "hashline": true,
                        "offset_line": 9999,
                        "limit_lines": 2
                    }),
                    5,
                ),
                ctx,
            )
            .await
            .expect("chunked 700 KiB hashline windowed read must succeed");

        assert_eq!(out.details_json["format"], "hashline");
        assert_eq!(out.details_json["truncated"], false);
        assert_eq!(out.details_json["file_hash"], expected_tag);
        let ContentBlock::Text { ref text } = out.content_blocks[0] else {
            panic!("expected text");
        };
        assert!(text.starts_with(&format!("[big.txt#{expected_tag}]")));
        assert!(text.contains("9999:line_09999_"));
        assert!(text.contains("10000:line_10000_"));
    }
}
