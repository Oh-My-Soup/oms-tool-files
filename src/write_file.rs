//! The brokered `write_file` (`write`) tool.
//!
//! All filesystem access runs strictly through [`oms_sdk::HostCapProxy::fs_write`] (and optional
//! [`oms_sdk::HostCapProxy::fs_read`] for pre-overwrite auto-generated header inspection) — never
//! ambient `std::fs`.

use std::sync::Arc;

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ConflictFootprint, ContentBlock, MountMode,
    RelativeResourcePath, ResourceHandleId, SchedulingClass, SpeculationClass, ToolDescriptor,
    ToolInvocation, ToolOutput,
};
use oms_sdk::{HostFsReadRequest, HostFsWriteRequest, SdkError, Tool, ToolExecutionContext};
use serde::Deserialize;

use crate::{
    DEFAULT_ROOT_HANDLE, ReadFileObserver, extract_fencing_epochs,
    hashline::{
        compute_hashline_tag, find_read_truncation_marker, normalize_lf_no_bom,
        strip_hashline_prefixes,
    },
    resolve_root_handle, workspace_write,
    write_guards::{
        WriteGuard, WriteGuardContext, WriteGuardDecision, detect_auto_generated, detect_shebang,
        format_auto_generated_denial, validate_write_target_path,
    },
};

/// Canonical tool identifier for [`WriteFileTool`].
pub const WRITE_FILE_TOOL_ID: &str = "write_file";

/// Short alias identifier (`write`) supported via [`WriteFileTool::with_tool_id`].
pub const WRITE_TOOL_ALIAS: &str = "write";

/// Default maximum payload size accepted by `write_file` (2 MiB).
pub const DEFAULT_MAX_WRITE_BYTES: usize = 2 * 1024 * 1024;

/// Hard upper ceiling on a single `write_file` payload (8 MiB, `CS-37`).
pub const MAX_WRITE_BYTES_CAP: usize = 8 * 1024 * 1024;

/// Maximum header bytes sniffed from an existing target file via `fs_read` when checking for
/// auto-generated file markers.
const AUTO_GENERATED_SNIFF_BYTES: u32 = 2048;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WriteFileInput {
    #[serde(default)]
    root_handle: Option<String>,
    path: String,
    content: String,
    #[serde(default)]
    create_parents: Option<bool>,
    #[serde(default)]
    overwrite: Option<bool>,
}

/// Brokered file-creation and overwrite tool (`write_file` / `write`).
///
/// Enforces:
/// - Strict brokered I/O through [`oms_sdk::HostCapProxy::fs_write`] (never ambient `std::fs`).
/// - Refusal of incomplete read-projection truncation markers before overwriting or creating files.
/// - Automatic stripping of accidental hashline prefixes (`N:xxxx|...` and `[path#TAG]\nN:...`).
/// - Auto-generated file guard (filename & leading comment banner detection).
/// - Pluggable pre-write [`WriteGuard`] hooks (plan-mode / read-only enforcement).
/// - Explicit bounded byte cap (`CS-37`).
/// - Shebang executable-hint metadata in `details_json` (without ambient `chmod`).
#[derive(Clone)]
pub struct WriteFileTool {
    tool_id: String,
    max_write_bytes: usize,
    block_auto_generated: bool,
    guards: Vec<Arc<dyn WriteGuard>>,
    observer: Option<ReadFileObserver>,
}

impl Default for WriteFileTool {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for WriteFileTool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WriteFileTool")
            .field("tool_id", &self.tool_id)
            .field("max_write_bytes", &self.max_write_bytes)
            .field("block_auto_generated", &self.block_auto_generated)
            .field("guard_count", &self.guards.len())
            .field("has_observer", &self.observer.is_some())
            .finish()
    }
}

impl WriteFileTool {
    /// Create a [`WriteFileTool`] with default settings (`tool_id = "write_file"`, 2 MiB cap,
    /// auto-generated guard enabled).
    pub fn new() -> Self {
        Self {
            tool_id: WRITE_FILE_TOOL_ID.to_owned(),
            max_write_bytes: DEFAULT_MAX_WRITE_BYTES,
            block_auto_generated: true,
            guards: Vec::new(),
            observer: None,
        }
    }

    /// Create a [`WriteFileTool`] registered under the short `"write"` tool identifier.
    pub fn as_write_alias() -> Self {
        Self::new().with_tool_id(WRITE_TOOL_ALIAS)
    }

    /// Override the advertised tool identifier (for example `"write"` or `"write_file"`).
    pub fn with_tool_id(mut self, tool_id: impl Into<String>) -> Self {
        let id = tool_id.into();
        if !id.is_empty() {
            self.tool_id = id;
        }
        self
    }

    /// Configure the maximum payload size in bytes (clamped to `1..=MAX_WRITE_BYTES_CAP`).
    pub fn with_max_write_bytes(mut self, max_bytes: usize) -> Self {
        self.max_write_bytes = max_bytes.clamp(1, MAX_WRITE_BYTES_CAP);
        self
    }

    /// Enable or disable the auto-generated file guard (default: `true`).
    pub const fn with_auto_generated_guard(mut self, enabled: bool) -> Self {
        self.block_auto_generated = enabled;
        self
    }

    /// Attach a pluggable pre-write [`WriteGuard`] (for example [`crate::PlanModeWriteGuard`] or
    /// [`crate::ReadOnlyWriteGuard`]). Multiple guards are evaluated in registration order; the
    /// first denial fails closed.
    pub fn with_write_guard(mut self, guard: Arc<dyn WriteGuard>) -> Self {
        self.guards.push(guard);
        self
    }

    /// Attach a post-write observer notified with `(relative_path, full_lf_text, None)` after a
    /// successful brokered write so host edit stores stay synchronized.
    pub fn with_observer(mut self, observer: ReadFileObserver) -> Self {
        self.observer = Some(observer);
        self
    }
}

#[async_trait]
impl Tool for WriteFileTool {
    #[expect(
        clippy::expect_used,
        reason = "DEFAULT_ROOT_HANDLE is a constant valid handle id"
    )]
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: self.tool_id.clone(),
            description: "Create or overwrite a UTF-8 file relative to an authorized root handle via the OMS Host Capability Broker. Strips accidental hashline prefixes (`N:xxxx|`), blocks auto-generated files and incomplete read projections, and reports shebang executable hints."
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
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Relative slash-separated file path beneath root_handle (no leading '/', no '..', no backslashes)."
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete UTF-8 file content to write."
                    },
                    "create_parents": {
                        "type": "boolean",
                        "description": "Create missing parent directories beneath root_handle (defaults to true)."
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Permit replacing an existing file (defaults to true)."
                    }
                },
                "required": ["path", "content"]
            }),
            scheduling_class: SchedulingClass::Write,
            conflict_footprint: Some(workspace_write()),
            approval_severity: ApprovalSeverity::Medium,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: vec![CapabilitySpec::FsWrite {
                root_handle: ResourceHandleId::new(DEFAULT_ROOT_HANDLE)
                    .expect("static root handle must be valid"),
                subpath: None,
                max_write_bytes: Some(self.max_write_bytes as u64),
            }],
        }
    }

    fn invocation_capabilities(
        &self,
        arguments: &serde_json::Value,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        let input: WriteFileInput = serde_json::from_value(arguments.clone()).map_err(|error| {
            SdkError::InvalidArgument(format!("invalid {} arguments: {error}", self.tool_id))
        })?;
        validate_write_target_path(&input.path, &input.content)?;
        let root_handle = resolve_root_handle(input.root_handle)?;
        let relative_path = RelativeResourcePath::parse(&input.path)?;
        if relative_path.is_root() {
            return Err(SdkError::InvalidArgument(format!(
                "{} requires a non-empty relative file path",
                self.tool_id
            )));
        }
        Ok(vec![CapabilitySpec::FsWrite {
            root_handle,
            subpath: Some(relative_path),
            max_write_bytes: Some(self.max_write_bytes as u64),
        }])
    }

    fn invocation_footprint(&self, arguments: &serde_json::Value) -> Option<ConflictFootprint> {
        let root_handle = arguments
            .get("root_handle")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let resolved = resolve_root_handle(root_handle).ok()?;
        Some(ConflictFootprint {
            write_resources: vec![resolved],
            ..ConflictFootprint::default()
        })
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(format!(
                "{} cancelled before execution",
                self.tool_id
            )));
        }

        let input: WriteFileInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid {} arguments: {error}", self.tool_id))
            })?;

        validate_write_target_path(&input.path, &input.content)?;

        let root_handle = resolve_root_handle(input.root_handle)?;
        let relative_path = RelativeResourcePath::parse(&input.path)?;
        if relative_path.is_root() {
            return Err(SdkError::InvalidArgument(format!(
                "{} requires a non-empty relative file path",
                self.tool_id
            )));
        }

        // Fast pre-check against hard cap before allocating stripped copies (`CS-37`).
        let hard_raw_ceiling = MAX_WRITE_BYTES_CAP.saturating_mul(2);
        if input.content.len() > hard_raw_ceiling {
            return Err(SdkError::InvalidArgument(format!(
                "write payload ({} bytes) exceeds hard safety cap ({MAX_WRITE_BYTES_CAP} bytes)",
                input.content.len()
            )));
        }

        // 1. Refuse incomplete read-projection truncation markers BEFORE stripping prefixes.
        if let Some(marker) = find_read_truncation_marker(&input.content) {
            return Err(SdkError::InvalidArgument(format!(
                "refusing to write `{}` from an incomplete read projection (found truncation marker `{marker}`); re-read the omitted ranges and write the complete file",
                relative_path.as_str()
            )));
        }

        // 2. Strip accidental hashline prefixes (`N:xxxx|...` or `[path#TAG]\nN:...`).
        let stripped = strip_hashline_prefixes(&input.content);
        let final_text = stripped.text;
        let final_bytes = final_text.as_bytes();

        // 3. Enforce configured bounded byte cap.
        if final_bytes.len() > self.max_write_bytes {
            return Err(SdkError::InvalidArgument(format!(
                "write payload for `{}` ({} bytes) exceeds maximum allowed size ({} bytes)",
                relative_path.as_str(),
                final_bytes.len(),
                self.max_write_bytes
            )));
        }

        let create_parents = input.create_parents.unwrap_or(true);
        let overwrite = input.overwrite.unwrap_or(true);

        // 4. Evaluate pluggable pre-write guards (plan-mode / read-only / custom policies).
        let guard_ctx = WriteGuardContext {
            root_handle: root_handle.clone(),
            relative_path: relative_path.clone(),
            byte_len: final_bytes.len(),
            overwrite,
        };
        for guard in &self.guards {
            if let WriteGuardDecision::Deny(reason) = guard.check_write(&guard_ctx) {
                return Err(SdkError::CapabilityDenied(reason));
            }
        }

        let (lease_epoch, policy_epoch, capability_epoch) = extract_fencing_epochs(&invocation);

        // 5. Auto-generated file guard (filename check + brokered existing-header check).
        if self.block_auto_generated {
            if let Some(matched) = detect_auto_generated(relative_path.as_str(), None) {
                return Err(SdkError::CapabilityDenied(format_auto_generated_denial(
                    relative_path.as_str(),
                    &matched,
                )));
            }
            if overwrite {
                match ctx
                    .host_caps
                    .fs_read(HostFsReadRequest {
                        root_handle: root_handle.clone(),
                        relative_path: relative_path.clone(),
                        offset: 0,
                        max_bytes: AUTO_GENERATED_SNIFF_BYTES,
                        lease_epoch,
                        policy_epoch,
                        capability_epoch,
                    })
                    .await
                {
                    Ok(existing) => {
                        if let Some(matched) =
                            detect_auto_generated(relative_path.as_str(), Some(&existing.content))
                        {
                            return Err(SdkError::CapabilityDenied(format_auto_generated_denial(
                                relative_path.as_str(),
                                &matched,
                            )));
                        }
                    }
                    Err(SdkError::StaleEpoch(msg)) => return Err(SdkError::StaleEpoch(msg)),
                    // Missing file or write-only proxy without read grant: proceed to brokered write.
                    Err(_) => {}
                }
            }
        }

        ctx.progress
            .emit(
                format!(
                    "writing {} ({} bytes) via host capability broker",
                    relative_path.as_str(),
                    final_bytes.len()
                ),
                Some(0),
                Some(final_bytes.len() as u64),
            )
            .await?;

        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(format!(
                "{} cancelled before broker host call",
                self.tool_id
            )));
        }

        let resp = ctx
            .host_caps
            .fs_write(HostFsWriteRequest {
                root_handle,
                relative_path: relative_path.clone(),
                content: final_bytes.to_vec(),
                create_parents,
                overwrite,
                lease_epoch,
                policy_epoch,
                capability_epoch,
            })
            .await?;

        ctx.progress
            .emit(
                format!(
                    "wrote {} bytes to {}",
                    resp.bytes_written,
                    relative_path.as_str()
                ),
                Some(resp.bytes_written),
                Some(resp.bytes_written),
            )
            .await?;

        let lf_text = normalize_lf_no_bom(&final_text);
        let file_hash = compute_hashline_tag(&lf_text);
        let shebang = detect_shebang(&final_text);

        if let Some(observer) = &self.observer {
            observer(relative_path.as_str(), &lf_text, None);
        }

        let mut summary_lines = vec![format!(
            "Wrote {} bytes to `{}` [{}#{file_hash}]",
            resp.bytes_written,
            relative_path.as_str(),
            relative_path.as_str()
        )];
        if stripped.stripped {
            summary_lines.push(
                "Note: auto-stripped hashline display prefixes from content before writing."
                    .to_owned(),
            );
        }
        if let Some(ref info) = shebang {
            summary_lines.push(format!(
                "[Hint: shebang `#!{}` detected; executable permission hint recorded]",
                info.interpreter
            ));
        }

        let mut details_json = serde_json::json!({
            "path": relative_path.as_str(),
            "bytes_written": resp.bytes_written,
            "file_hash": file_hash,
            "stripped_hashline_prefixes": stripped.stripped,
            "executable_hint": shebang.is_some(),
        });
        if let (Some(info), Some(map)) = (shebang, details_json.as_object_mut()) {
            map.insert(
                "shebang_interpreter".to_owned(),
                serde_json::Value::String(info.interpreter),
            );
        }

        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text {
                text: summary_lines.join("\n"),
            }],
            details_json,
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}
