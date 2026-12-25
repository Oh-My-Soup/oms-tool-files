//! The only way in this crate to read file content through the broker.

use oms_contracts::{CapabilitySpec, RelativeResourcePath, ResourceHandleId};
use oms_sdk::{
    EpochSnapshot, HostFsReadRequest, HostFsReadResponse, SdkError, ToolExecutionContext,
    fs_grant::authorize_fs_read,
};

/// Reads files below one root and checks the grants of the call before each request.
///
/// The broker of a built-in tool does not know these grants, so nothing after this check would
/// stop a read that goes beyond them.
#[derive(Clone, Copy)]
pub(crate) struct GrantedReader<'call> {
    pub(crate) ctx: &'call ToolExecutionContext,
    pub(crate) root_handle: &'call ResourceHandleId,
    pub(crate) granted_capabilities: &'call [CapabilitySpec],
    pub(crate) epochs: EpochSnapshot,
}

impl GrantedReader<'_> {
    /// The largest single request for `path`, up to `wanted` bytes, that a grant allows.
    pub(crate) fn allowed_request_size(
        &self,
        path: &RelativeResourcePath,
        wanted: u32,
    ) -> Option<u32> {
        self.granted_capabilities
            .iter()
            .filter_map(|cap| match cap {
                CapabilitySpec::FsRead { constraints, .. } => Some(constraints.max_read_bytes),
                _ => None,
            })
            .map(|limit| {
                limit.map_or(wanted, |bytes| {
                    u32::try_from(bytes).unwrap_or(u32::MAX).min(wanted)
                })
            })
            .filter(|size| self.allows(path, *size))
            .max()
    }

    /// Read at most `max_bytes` bytes of `path`, or fail without a request if no grant allows it.
    pub(crate) async fn read(
        &self,
        path: &RelativeResourcePath,
        offset: u64,
        max_bytes: u32,
    ) -> Result<HostFsReadResponse, SdkError> {
        if !self.allows(path, max_bytes) {
            return Err(SdkError::CapabilityDenied(format!(
                "read of `{}` under root `{}` denied by granted capabilities",
                path.as_str(),
                self.root_handle
            )));
        }

        self.ctx
            .host_caps
            .fs_read(HostFsReadRequest {
                root_handle: self.root_handle.clone(),
                relative_path: path.clone(),
                offset,
                max_bytes,
                lease_epoch: self.epochs.lease_epoch,
                policy_epoch: self.epochs.policy_epoch,
                capability_epoch: self.epochs.capability_epoch,
            })
            .await
    }

    fn allows(&self, path: &RelativeResourcePath, max_bytes: u32) -> bool {
        authorize_fs_read(
            self.granted_capabilities,
            self.root_handle,
            path,
            u64::from(max_bytes),
        )
    }
}
