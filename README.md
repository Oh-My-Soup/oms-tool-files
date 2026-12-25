# oms-tool-files

Read-only brokered file tools for [OMS](https://github.com/Oh-My-Soup/oms-next). The agent can read files and list directories in the workspace strictly through the host's capability broker (`HostCapProxy`). This crate also provides brokered `GlobTool` and `GrepTool` library implementations whose host registration in `oms-next` is tracked in [Oh-My-Soup/oms-next#17](https://github.com/Oh-My-Soup/oms-next/issues/17).

## Use

```bash
oms-next module enable files --apply
```

| Tool | What it does |
| --- | --- |
| `read_file` | Reads a file by relative path (defaulting `root_handle` to `"workspace"` when omitted). 256 KiB by default, 512 KiB per chunk at most. Supports inline selectors (`path.rs:10-50`, `path.rs:-20`, `path.rs:10-20,40-50`, `path.rs:conflicts`, `path.rs:raw`), read-only Jupyter `.ipynb` cell views (pass `hashline: true` or `offset_line`/`limit_lines` to read numbered JSON lines with `[PATH#TAG]` for `edit`, or `:raw` for verbatim JSON), multimodal raster images (PNG/JPEG/WebP/GIF when a session image blob recorder is attached), opt-in suffix-match path suggestions on `NotFound`, and pluggable internal URI dispatch. Line numbers count, while the `[PATH#TAG]` line and up to 256 bytes of cut notices come on top. Non-UTF-8 content is returned as base64. |
| `list_dir` | Lists a directory (defaulting `root_handle` to `"workspace"` when omitted). 256 entries by default, 4096 at most. |

The enable command also adds `files` to the `tools` config key. If you pass `--tools`, include `files`. They are skipped when `oms-next` is launched from `$HOME`.

Links are not followed. On Windows, junctions, data streams (`a.txt:b`), device names (`NUL`) and short names (`SECRET~1`) are refused too.

## Permissions

- Files: read and list the workspace, including subdirectories. Reads are limited to 512 KiB per chunk. `oms-tool-files` is strictly read-only; file writes belong in `oms-tool-edit`.

## Development

Requires Rust 1.100.1. Clone `oms-contracts` and `oms-platform` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
