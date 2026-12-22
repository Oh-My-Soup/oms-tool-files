# oms-tool-files

Read-only file tools for [OMS](https://github.com/Oh-My-Soup/oms-next). The agent can read files and list directories in the workspace through the host's capability broker.

## Use

```bash
oms-next module enable files --apply
```

| Tool | What it does |
| --- | --- |
| `read_file` | Reads a file by relative path. 256 KiB by default, 512 KiB at most. Line numbers count, but the `[PATH#TAG]` line and up to 256 bytes of notes about missing lines come on top. Non-UTF-8 content is returned as base64 |
| `list_dir` | Lists a directory. 256 entries by default, 4096 at most |

The enable command also adds `files` to the `tools` config key. If you pass `--tools`, include `files`. They are skipped when `oms-next` is launched from `$HOME`.

Links are not followed. On Windows, junctions, data streams (`a.txt:b`), device names (`NUL`) and short names (`SECRET~1`) are refused too.

## Permissions

- Files: read and list the workspace, including subdirectories. Reads are limited to 512 KiB each.

## Development

Requires Rust 1.100.1. Clone `oms-contracts` and `oms-platform` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
