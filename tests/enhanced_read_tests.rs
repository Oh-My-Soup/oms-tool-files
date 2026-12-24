//! Integration tests for enhanced `read_file` capabilities:
//! - default `"workspace"` `root_handle`
//! - inline path selectors (`:10-50`, `:-20`, `:10-20,40-50`, `:conflicts`, `:raw`)
//! - fuzzy suffix-match fallback & ambiguity suggestions
//! - `.ipynb` clean editable cell view
//! - multimodal `ContentBlock::ImageRef` return with byte cap and provider-support roundtrip
//! - pluggable `InternalUriResolver` dispatch across all 8 schemes + fail-closed defaults

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ArtifactDigest, AuthorizationBinding, BlobRef, BranchId, CapabilityEpoch, ContentBlock,
    ContentDigest, LeaseEpoch, LogicalCallId, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
    SessionId, ToolInvocation, TurnId,
};
use oms_provider_support::media::{
    AllowedImageMime, InMemoryImagePayloadResolver, resolve_and_encode_image_ref,
};
use oms_sdk::{
    CancelSignal, EarlierSettled, HostCapProxy, HostFsEntryKind, HostFsGlobEntry,
    HostFsGlobRequest, HostFsGlobResponse, HostFsListRequest, HostFsListResponse,
    HostFsReadRequest, HostFsReadResponse, ProgressReporter, SdkError, Tool, ToolExecutionContext,
};
use oms_tool_files::{
    InternalUriRegistry, InternalUriResolver, InternalUriScheme, ObservableReadFileTool,
    ParsedInternalUri, ReadFileTool, ResolvedInternalResource,
};

struct EnhancedMockProxy {
    allowed_roots: Vec<ResourceHandleId>,
    expected_lease: LeaseEpoch,
    files: BTreeMap<String, Vec<u8>>,
}

impl EnhancedMockProxy {
    fn new(allowed_roots: &[&str], expected_lease: u64) -> Self {
        Self {
            allowed_roots: allowed_roots
                .iter()
                .map(|root| ResourceHandleId::new(*root).unwrap())
                .collect(),
            expected_lease: LeaseEpoch::new(expected_lease),
            files: BTreeMap::new(),
        }
    }

    fn insert_text(&mut self, path: &str, text: &str) {
        self.files.insert(path.to_owned(), text.as_bytes().to_vec());
    }

    fn insert_bytes(&mut self, path: &str, bytes: Vec<u8>) {
        self.files.insert(path.to_owned(), bytes);
    }
}

#[async_trait]
impl HostCapProxy for EnhancedMockProxy {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        if !self.allowed_roots.contains(&req.root_handle) {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        let Some(bytes) = self.files.get(req.relative_path.as_str()) else {
            return Err(SdkError::NotFound(req.relative_path.as_str().to_owned()));
        };
        let start = usize::try_from(req.offset)
            .unwrap_or(bytes.len())
            .min(bytes.len());
        let end = start
            .saturating_add(req.max_bytes as usize)
            .min(bytes.len());
        Ok(HostFsReadResponse {
            content: bytes[start..end].to_vec(),
            eof: end == bytes.len(),
            total_size: bytes.len() as u64,
        })
    }

    async fn fs_list(&self, _req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        Ok(HostFsListResponse {
            entries: Vec::new(),
            truncated: false,
        })
    }

    async fn fs_glob(&self, req: HostFsGlobRequest) -> Result<HostFsGlobResponse, SdkError> {
        if !self.allowed_roots.contains(&req.root_handle) {
            return Err(SdkError::CapabilityDenied("unauthorized root".into()));
        }
        if req.lease_epoch != self.expected_lease {
            return Err(SdkError::StaleEpoch("stale lease_epoch".into()));
        }
        let entries: Vec<HostFsGlobEntry> = self
            .files
            .iter()
            .filter(|(path, _)| oms_platform_fs_safe::glob_match(&req.pattern, path))
            .take(req.max_results as usize)
            .map(|(path, bytes)| HostFsGlobEntry {
                relative_path: RelativeResourcePath::parse(path).unwrap(),
                kind: HostFsEntryKind::File,
                byte_size: bytes.len() as u64,
            })
            .collect();
        Ok(HostFsGlobResponse {
            entries,
            truncated: false,
        })
    }
}

fn make_invocation(arguments_json: serde_json::Value, lease_epoch: u64) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::new(1),
        tool_id: "read_file".to_owned(),
        arguments_json,
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: Some(AuthorizationBinding {
            module_digest: ArtifactDigest::sha256_of(b"oms-tool-files"),
            tool_id: "read_file".to_owned(),
            finalized_op_digest: ContentDigest::sha256_of(b"op"),
            resolved_resource_ids: vec![ResourceHandleId::new("workspace").unwrap()],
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

fn make_ctx(proxy: Arc<dyn HostCapProxy>) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: proxy,
        progress: ProgressReporter::noop(LogicalCallId::new(1)),
        cancel: CancelSignal::never(),
        earlier_settled: EarlierSettled::default(),
    }
}

fn text_of(output: &oms_contracts::ToolOutput) -> &str {
    match &output.content_blocks[0] {
        ContentBlock::Text { text } => text,
        other => panic!("expected text block, got {other:?}"),
    }
}

#[tokio::test]
async fn read_file_defaults_root_handle_to_workspace_and_preserves_explicit_handle() {
    let mut proxy = EnhancedMockProxy::new(&["workspace", "workspace-root"], 5);
    proxy.insert_text("hello.rs", "fn main() {}\n");
    let proxy = Arc::new(proxy);

    // Omitting `root_handle` resolves to `"workspace"`.
    let implicit = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "hello.rs" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("omitted root_handle must default to workspace");
    assert_eq!(text_of(&implicit), "fn main() {}\n");

    // Explicit `root_handle` still works identically.
    let explicit = ReadFileTool
        .execute(
            make_invocation(
                serde_json::json!({
                    "root_handle": "workspace-root",
                    "path": "hello.rs"
                }),
                5,
            ),
            make_ctx(proxy),
        )
        .await
        .expect("explicit root_handle must still work");
    assert_eq!(text_of(&explicit), "fn main() {}\n");
}

#[tokio::test]
async fn read_file_supports_inline_range_tail_multirange_and_raw_selectors() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    let content = (1..=10)
        .map(|num| format!("line-{num}"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    proxy.insert_text("src/demo.rs", &content);
    let proxy = Arc::new(proxy);

    let observed = Arc::new(Mutex::new(Vec::<Option<Vec<u32>>>::new()));
    let obs_clone = Arc::clone(&observed);
    let tool = ObservableReadFileTool::new()
        .with_default_hashline(true)
        .with_observer(Arc::new(move |_, _, lines| {
            obs_clone.lock().unwrap().push(lines.map(<[u32]>::to_vec));
        }));

    // 1. Single range `src/demo.rs:3-5`.
    let range_out = tool
        .execute(
            make_invocation(serde_json::json!({ "path": "src/demo.rs:3-5" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("range selector must succeed");
    assert_eq!(range_out.details_json["format"], "hashline");
    assert!(text_of(&range_out).contains("\n…\n3:line-3\n4:line-4\n5:line-5\n…"));

    // 2. Tail selector `src/demo.rs:-3` -> last 3 lines (8, 9, 10).
    let tail_out = tool
        .execute(
            make_invocation(serde_json::json!({ "path": "src/demo.rs:-3" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("tail selector must succeed");
    assert!(text_of(&tail_out).contains("\n…\n8:line-8\n9:line-9\n10:line-10"));
    assert!(!text_of(&tail_out).ends_with("\n…"));

    // 3. Multi-range `src/demo.rs:1-2,8-9`.
    let multi_out = tool
        .execute(
            make_invocation(serde_json::json!({ "path": "src/demo.rs:1-2,8-9" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("multi-range selector must succeed");
    assert!(text_of(&multi_out).contains("\n1:line-1\n2:line-2\n…\n8:line-8\n9:line-9\n…"));

    // 4. `:raw` disables hashline even when `default_hashline` is true.
    let raw_out = tool
        .execute(
            make_invocation(serde_json::json!({ "path": "src/demo.rs:raw" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect(":raw selector must succeed");
    assert_eq!(raw_out.details_json["format"], "raw");
    assert_eq!(text_of(&raw_out), content);

    // 5. Compound range + `:raw` (`src/demo.rs:4-6:raw`).
    let raw_range = tool
        .execute(
            make_invocation(serde_json::json!({ "path": "src/demo.rs:4-6:raw" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("compound :raw range must succeed");
    assert_eq!(raw_range.details_json["format"], "raw");
    assert_eq!(text_of(&raw_range), "line-4\nline-5\nline-6");

    // Verify observer saw exact line spans.
    {
        let seen = observed.lock().unwrap();
        assert_eq!(seen[0], Some(vec![3, 4, 5]));
        assert_eq!(seen[1], Some(vec![8, 9, 10]));
        assert_eq!(seen[2], Some(vec![1, 2, 8, 9]));
        assert_eq!(seen[3], None);
        assert_eq!(seen[4], Some(vec![4, 5, 6]));
    }

    // Invalid selectors fail closed.
    for bad in [
        "src/demo.rs:0",
        "src/demo.rs:5-2",
        "src/demo.rs:-0",
        "src/demo.rs:conflicts:1-2",
        "../secret.rs:1-5",
    ] {
        let err = tool
            .execute(
                make_invocation(serde_json::json!({ "path": bad }), 5),
                make_ctx(proxy.clone()),
            )
            .await
            .expect_err("invalid selector or traversal must fail");
        assert!(
            matches!(err, SdkError::InvalidArgument(_) | SdkError::Contract(_)),
            "unexpected error for {bad}: {err:?}"
        );
    }
}

#[tokio::test]
async fn read_file_conflicts_selector_scans_and_formats_git_merge_blocks() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    let conflicted = concat!(
        "fn setup() {}\n",
        "<<<<<<< HEAD\n",
        "let mode = \"ours\";\n",
        "||||||| base\n",
        "let mode = \"base\";\n",
        "=======\n",
        "let mode = \"theirs\";\n",
        ">>>>>>> feature/branch\n",
        "fn done() {}\n",
    );
    proxy.insert_text("src/merge.rs", conflicted);
    proxy.insert_text("src/clean.rs", "fn clean() {}\n");
    let proxy = Arc::new(proxy);

    let out = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "src/merge.rs:conflicts" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect(":conflicts selector must succeed");

    assert_eq!(out.details_json["format"], "conflicts");
    assert_eq!(out.details_json["conflict_count"], 1);
    assert_eq!(out.details_json["conflicts"][0]["start_line"], 2);
    assert_eq!(out.details_json["conflicts"][0]["separator_line"], 6);
    assert_eq!(out.details_json["conflicts"][0]["end_line"], 8);
    assert_eq!(out.details_json["conflicts"][0]["ours_label"], "HEAD");
    assert_eq!(
        out.details_json["conflicts"][0]["theirs_label"],
        "feature/branch"
    );
    assert!(text_of(&out).contains("conflict #1 (lines 2-8)"));
    assert!(text_of(&out).contains("2:<<<<<<< HEAD"));

    let clean = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "src/clean.rs:conflicts" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect(":conflicts on clean file must succeed");
    assert_eq!(clean.details_json["conflict_count"], 0);
    assert!(text_of(&clean).contains("No git merge conflicts found"));
}

#[tokio::test]
async fn read_file_fuzzy_suffix_fallback_resolves_unique_and_suggests_ambiguous() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    proxy.insert_text(
        "crates/deep/src/unique_mod.rs",
        "pub const OK: bool = true;\n",
    );
    proxy.insert_text("crates/a/src/common.rs", "// a\n");
    proxy.insert_text("crates/b/src/common.rs", "// b\n");
    let proxy = Arc::new(proxy);

    // 1. Unique suffix match automatically resolves and records metadata.
    let resolved = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "unique_mod.rs" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("unique suffix match must auto-resolve");
    assert_eq!(text_of(&resolved), "pub const OK: bool = true;\n");
    assert_eq!(
        resolved.details_json["resolved_path"],
        "crates/deep/src/unique_mod.rs"
    );
    assert_eq!(
        resolved.details_json["suffix_resolution"]["from"],
        "unique_mod.rs"
    );
    assert_eq!(
        resolved.details_json["suffix_resolution"]["to"],
        "crates/deep/src/unique_mod.rs"
    );

    // 2. Ambiguous suffix match fails closed with candidate suggestions.
    let ambiguous = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "common.rs" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect_err("ambiguous suffix must fail closed with suggestions");
    match ambiguous {
        SdkError::NotFound(msg) => {
            assert!(msg.contains("crates/a/src/common.rs"), "msg={msg}");
            assert!(msg.contains("crates/b/src/common.rs"), "msg={msg}");
        }
        other => panic!("expected NotFound with suggestions, got {other:?}"),
    }
}

#[tokio::test]
async fn read_file_projects_ipynb_as_clean_editable_cells_and_raw_returns_json() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    let notebook_json = serde_json::json!({
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Analysis\n", "See `# %% [code] cell:9` below"]
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [],
                "source": ["x = 21 * 2\n", "# %% [markdown] cell:5\n", "print(x)"]
            },
            {
                "cell_type": "raw",
                "metadata": {},
                "source": "raw-block"
            }
        ],
        "metadata": {
            "language_info": { "name": "python" }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    })
    .to_string();
    proxy.insert_text("notebooks/demo.ipynb", &notebook_json);
    let proxy = Arc::new(proxy);

    // Default read returns clean editable cell view with escaped embedded markers.
    let clean = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "notebooks/demo.ipynb" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("ipynb clean view must succeed");
    assert_eq!(clean.details_json["notebook"], true);
    assert_eq!(clean.details_json["cell_count"], 3);
    assert_eq!(clean.details_json["notebook_language"], "python");
    let body = text_of(&clean);
    assert!(body.contains("# %% [markdown] cell:0\n# Analysis"));
    assert!(body.contains("# %% [code] cell:1\nx = 21 * 2\n# %%% [markdown] cell:5\nprint(x)"));
    assert!(body.contains("# %% [raw] cell:2\nraw-block"));

    // Inline selector slices the projected cell view.
    let sliced = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "notebooks/demo.ipynb:1-2" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("ipynb with line selector must succeed");
    assert!(text_of(&sliced).contains("1:# %% [markdown] cell:0\n2:# Analysis"));

    // `:raw` returns the raw JSON verbatim.
    let raw = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "notebooks/demo.ipynb:raw" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect("ipynb :raw must return raw json");
    assert_eq!(text_of(&raw), notebook_json);
    assert!(raw.details_json.get("notebook").is_none());
}

/// Minimal valid 1x1 PNG header + IHDR bytes.
fn sample_png_bytes() -> Vec<u8> {
    let mut bytes = vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, // PNG signature
        0x00, 0x00, 0x00, 0x0D, // IHDR length
        b'I', b'H', b'D', b'R', // IHDR chunk type
        0x00, 0x00, 0x00, 0x10, // width = 16
        0x00, 0x00, 0x00, 0x08, // height = 8
        0x08, 0x02, 0x00, 0x00, 0x00, // bit depth, color type, etc.
    ];
    bytes.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]); // CRC placeholder
    bytes
}

/// Minimal valid JPEG magic + SOF0 header (width=32, height=24).
fn sample_jpeg_bytes() -> Vec<u8> {
    vec![
        0xFF, 0xD8, 0xFF, 0xC0, // SOI + SOF0
        0x00, 0x0B, // segment length = 11
        0x08, // precision
        0x00, 0x18, // height = 24
        0x00, 0x20, // width = 32
        0x03, 0x01, 0x11, 0x00, // component info
        0xFF, 0xD9, // EOI
    ]
}

/// Minimal valid WebP VP8X header (width=64, height=48).
fn sample_webp_bytes() -> Vec<u8> {
    vec![
        b'R', b'I', b'F', b'F', 0x16, 0x00, 0x00, 0x00, b'W', b'E', b'B', b'P', b'V', b'P', b'8',
        b'X', 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 63, 0, 0, // width - 1 = 63
        47, 0, 0, // height - 1 = 47
    ]
}

/// Minimal valid `GIF89a` header (width=4, height=2).
fn sample_gif_bytes() -> Vec<u8> {
    vec![
        b'G', b'I', b'F', b'8', b'9', b'a', 0x04, 0x00, // width = 4
        0x02, 0x00, // height = 2
        0x00, 0x00, 0x00, 0x3B,
    ]
}

#[tokio::test]
async fn read_file_returns_multimodal_image_ref_for_raster_formats_with_byte_cap() {
    let mut proxy = EnhancedMockProxy::new(&["workspace"], 5);
    let png = sample_png_bytes();
    let jpeg = sample_jpeg_bytes();
    let webp = sample_webp_bytes();
    let gif = sample_gif_bytes();
    proxy.insert_bytes("assets/logo.png", png.clone());
    proxy.insert_bytes("assets/photo.jpg", jpeg.clone());
    proxy.insert_bytes("assets/banner.webp", webp.clone());
    proxy.insert_bytes("assets/anim.gif", gif.clone());
    let proxy = Arc::new(proxy);

    let blob_store = Arc::new(Mutex::new(InMemoryImagePayloadResolver::new()));
    let store_clone = Arc::clone(&blob_store);
    let tool = ObservableReadFileTool::new()
        .with_default_hashline(true)
        .with_image_blob_recorder(Arc::new(move |blob_ref, _media_type, bytes| {
            store_clone
                .lock()
                .unwrap()
                .insert(blob_ref.clone(), bytes.to_vec());
            Ok(())
        }));

    for (path, expected_mime, expected_w, expected_h, raw_bytes) in [
        ("assets/logo.png", AllowedImageMime::Png, 16, 8, &png),
        ("assets/photo.jpg", AllowedImageMime::Jpeg, 32, 24, &jpeg),
        ("assets/banner.webp", AllowedImageMime::Webp, 64, 48, &webp),
        ("assets/anim.gif", AllowedImageMime::Gif, 4, 2, &gif),
    ] {
        let out = tool
            .execute(
                make_invocation(serde_json::json!({ "path": path }), 5),
                make_ctx(proxy.clone()),
            )
            .await
            .expect("raster image read must succeed");

        assert_eq!(out.details_json["encoding"], "image");
        assert_eq!(out.details_json["media_type"], expected_mime.as_mime_str());
        assert_eq!(out.details_json["width"], expected_w);
        assert_eq!(out.details_json["height"], expected_h);
        assert_eq!(out.artifacts.len(), 1);
        assert_eq!(out.artifacts[0].byte_size, raw_bytes.len() as u64);

        let expected_blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(raw_bytes));
        assert!(out.content_blocks.iter().any(|block| {
            matches!(
                block,
                ContentBlock::ImageRef { blob_ref, media_type }
                    if *blob_ref == expected_blob_ref
                        && media_type == expected_mime.as_mime_str()
            )
        }));

        // Verify end-to-end compatibility with Wave 0 `oms_provider_support::media`.
        let resolver_snapshot = blob_store.lock().unwrap().clone();
        let encoded = resolve_and_encode_image_ref(
            &expected_blob_ref,
            expected_mime.as_mime_str(),
            &resolver_snapshot,
            None,
        )
        .expect("provider media resolver must decode ImageRef recorded by read_file");
        assert_eq!(encoded.media_type(), expected_mime);
        assert_eq!(encoded.raw_byte_len(), raw_bytes.len());
    }

    // Tight image byte cap rejects oversized raster image fail-closed.
    let tight_tool = ObservableReadFileTool::new().with_max_image_bytes(16);
    let oversized_err = tight_tool
        .execute(
            make_invocation(serde_json::json!({ "path": "assets/logo.png" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect_err("image exceeding max_image_bytes must fail closed");
    assert!(
        matches!(oversized_err, SdkError::InvalidArgument(ref msg) if msg.contains("exceeds maximum image read size"))
    );
}

struct EchoUriHandler {
    label: &'static str,
}

#[async_trait]
impl InternalUriResolver for EchoUriHandler {
    async fn resolve(
        &self,
        uri: &ParsedInternalUri,
        _invocation: &ToolInvocation,
        _ctx: &ToolExecutionContext,
    ) -> Result<ResolvedInternalResource, SdkError> {
        let mut resource = ResolvedInternalResource::text(
            uri.canonical_uri.clone(),
            format!(
                "{}:line1\n{}:target={}\n{}:line3\n",
                self.label, self.label, uri.target, self.label
            ),
        );
        resource.metadata = serde_json::json!({ "handler": self.label });
        Ok(resource)
    }
}

#[tokio::test]
async fn read_file_dispatches_all_internal_uri_schemes_and_fails_closed_when_unregistered() {
    let proxy = Arc::new(EnhancedMockProxy::new(&["workspace"], 5));

    // 1. Default `ReadFileTool` (and unconfigured `ObservableReadFileTool`) fails closed on all 8 schemes.
    for scheme in InternalUriScheme::ALL {
        let uri = format!("{}://sample/item", scheme.as_str());
        let err = ReadFileTool
            .execute(
                make_invocation(serde_json::json!({ "path": uri }), 5),
                make_ctx(proxy.clone()),
            )
            .await
            .expect_err("unregistered internal URI scheme must fail closed");
        assert!(
            matches!(err, SdkError::CapabilityDenied(ref msg) if msg.contains("not registered")),
            "expected CapabilityDenied for {scheme}, got {err:?}"
        );
    }

    // 2. Unknown URI scheme fails closed with InvalidArgument (never treated as relative path).
    let unknown_err = ReadFileTool
        .execute(
            make_invocation(serde_json::json!({ "path": "http://example.com/doc" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect_err("unknown URI scheme must fail closed");
    assert!(matches!(unknown_err, SdkError::InvalidArgument(_)));

    // 3. Register all 8 schemes in `InternalUriRegistry` and verify dispatch + selectors.
    let mut registry = InternalUriRegistry::new();
    for (scheme, label) in [
        (InternalUriScheme::Help, "help"),
        (InternalUriScheme::Skill, "skill"),
        (InternalUriScheme::Local, "local"),
        (InternalUriScheme::Spill, "spill"),
        (InternalUriScheme::Mcp, "mcp"),
        (InternalUriScheme::Proc, "proc"),
        (InternalUriScheme::Rule, "rule"),
        (InternalUriScheme::Memory, "memory"),
    ] {
        registry = registry.register(scheme, Arc::new(EchoUriHandler { label }));
    }

    let tool = ObservableReadFileTool::new().with_uri_resolver(Arc::new(registry));

    for scheme in InternalUriScheme::ALL {
        let uri = format!("{}://topic/alpha", scheme.as_str());
        let out = tool
            .execute(
                make_invocation(serde_json::json!({ "path": uri }), 5),
                make_ctx(proxy.clone()),
            )
            .await
            .expect("registered internal URI must resolve");
        assert_eq!(out.details_json["scheme"], scheme.as_str());
        assert_eq!(
            out.details_json["uri"],
            format!("{}://topic/alpha", scheme.as_str())
        );
        assert_eq!(out.details_json["handler"], scheme.as_str());
        assert!(text_of(&out).contains(&format!("{}:target=topic/alpha", scheme.as_str())));
    }

    // 4. Inline line and tail selectors work seamlessly on internal URIs.
    let spill_slice = tool
        .execute(
            make_invocation(
                serde_json::json!({ "path": "spill://call-42/stdout.log:2-3:raw" }),
                5,
            ),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("internal URI with :2-3:raw must succeed");
    assert_eq!(
        text_of(&spill_slice),
        "spill:target=call-42/stdout.log\nspill:line3"
    );

    let proc_tail = tool
        .execute(
            make_invocation(serde_json::json!({ "path": "proc://bg-1/out:-1" }), 5),
            make_ctx(proxy.clone()),
        )
        .await
        .expect("internal URI with tail selector must succeed");
    assert!(text_of(&proc_tail).contains("3:proc:line3"));

    // 5. Partial registry still fails closed on unregistered schemes.
    let partial_registry = InternalUriRegistry::new().register(
        InternalUriScheme::Help,
        Arc::new(EchoUriHandler { label: "help" }),
    );
    let partial_tool = ObservableReadFileTool::new().with_uri_resolver(Arc::new(partial_registry));
    let denied = partial_tool
        .execute(
            make_invocation(serde_json::json!({ "path": "memory://secret" }), 5),
            make_ctx(proxy),
        )
        .await
        .expect_err("unregistered scheme in partial registry must fail closed");
    assert!(matches!(denied, SdkError::CapabilityDenied(_)));
}
