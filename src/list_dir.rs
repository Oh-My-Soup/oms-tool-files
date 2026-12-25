//! The `list_dir` tool.

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ConflictFootprint, ContentBlock, FsConstraints, MountMode,
    RelativeResourcePath, ResourceHandleId, SchedulingClass, SpeculationClass, ToolDescriptor,
    ToolInvocation, ToolOutput,
};
use oms_sdk::{
    EpochSnapshot, HostFsListRequest, SdkError, Tool, ToolExecutionContext,
    fs_grant::authorize_fs_list,
};
use serde::Deserialize;

use crate::{DEFAULT_ROOT_HANDLE, resolve_root_handle, workspace_read};

/// Default maximum directory entries returned by `list_dir` when `max_entries` is omitted.
pub const DEFAULT_MAX_LIST_ENTRIES: u32 = 256;

/// Hard upper bound on directory entries returned by a single `list_dir` invocation.
pub const MAX_LIST_ENTRIES_CAP: u32 = 4096;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ListDirInput {
    #[serde(default)]
    root_handle: Option<String>,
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
                        "description": "Opaque host-authorized root directory handle (defaults to \"workspace\" when omitted)."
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
                }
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

    fn invocation_capabilities(
        &self,
        arguments: &serde_json::Value,
    ) -> Result<Vec<CapabilitySpec>, SdkError> {
        let input: ListDirInput = serde_json::from_value(arguments.clone()).map_err(|error| {
            SdkError::InvalidArgument(format!("invalid list_dir arguments: {error}"))
        })?;
        let root_handle = resolve_root_handle(input.root_handle)?;
        let relative_path = match input.path {
            None => RelativeResourcePath::root(),
            Some(raw) => RelativeResourcePath::parse(&raw)?,
        };
        if matches!(input.max_entries, Some(0)) {
            return Err(SdkError::InvalidArgument(
                "list_dir max_entries must be >= 1".into(),
            ));
        }
        Ok(vec![CapabilitySpec::FsRead {
            root_handle,
            subpath: (!relative_path.is_root()).then_some(relative_path),
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: false,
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
                "list_dir cancelled before execution".into(),
            ));
        }

        let input: ListDirInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid list_dir arguments: {error}"))
            })?;

        let root_handle = resolve_root_handle(input.root_handle)?;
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

        // Fail closed (`CS-34`): require an explicit matching list grant; empty grants never bypass.
        if !authorize_fs_list(
            &invocation.granted_capabilities,
            &root_handle,
            &relative_path,
        ) {
            return Err(SdkError::CapabilityDenied(format!(
                "list_dir on `{}` under root `{root_handle}` denied by granted capabilities",
                relative_path.as_str()
            )));
        }

        let epochs = EpochSnapshot::from_invocation(&invocation);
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
                lease_epoch: epochs.lease_epoch,
                policy_epoch: epochs.policy_epoch,
                capability_epoch: epochs.capability_epoch,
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

        let mut lines: Vec<String> = resp
            .entries
            .iter()
            .map(|entry| {
                if entry.is_dir {
                    format!("{}/", entry.name)
                } else {
                    format!("{} ({} bytes)", entry.name, entry.byte_size)
                }
            })
            .collect();
        if resp.truncated {
            lines.push(format!(
                "[Partial listing: showing {entry_count} entries, but the directory has more; pass a larger `max_entries` (at most {MAX_LIST_ENTRIES_CAP})]"
            ));
        }
        let text = lines.join("\n");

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
