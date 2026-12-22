//! `oms-tool-files` — Out-of-process confined Protobuf RPC tool binary (RFC-0001 Phase 1C).
//!
//! Serves `read_file` and `list_dir` over stdin/stdout using Tokio's `current_thread`
//! runtime (compatible with `oms-confinement` zero-FS Landlock + seccomp-BPF).
//!
//! Also supports `--probe-direct-read <path>` strictly for Scenario 7 OS confinement
//! integration tests to prove Linux Landlock blocks direct filesystem reads (`EACCES`)
//! even if a compromised or buggy tool bypasses the Host Capability Broker.

#![forbid(unsafe_code)]
#![expect(
    clippy::print_stderr,
    reason = "startup and exit diagnostics go to stderr; stdout carries only RPC frames"
)]

use std::{env, process::ExitCode, time::Duration};

use oms_contracts::ConnectionEpoch;
use oms_tool_files::build_rpc_server;

enum CliMode {
    ServeRpc { connection_epoch: ConnectionEpoch },
    ProbeDirectRead { path: String },
}

fn parse_cli_args<I>(args: I) -> Result<CliMode, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter().skip(1);
    let mut connection_epoch: Option<ConnectionEpoch> = None;
    let mut probe_direct_read: Option<String> = None;

    while let Some(arg) = iter.next() {
        if arg == "--connection-epoch" {
            let val = iter
                .next()
                .ok_or_else(|| "missing value for --connection-epoch".to_owned())?;
            connection_epoch = Some(parse_epoch(&val)?);
        } else if let Some(val) = arg.strip_prefix("--connection-epoch=") {
            connection_epoch = Some(parse_epoch(val)?);
        } else if arg == "--probe-direct-read" {
            let path = iter
                .next()
                .ok_or_else(|| "missing path for --probe-direct-read".to_owned())?;
            probe_direct_read = Some(path);
        } else if let Some(path) = arg.strip_prefix("--probe-direct-read=") {
            probe_direct_read = Some(path.to_owned());
        } else {
            return Err(format!("unknown argument `{arg}`"));
        }
    }

    if let Some(path) = probe_direct_read {
        if connection_epoch.is_some() {
            return Err(
                "--probe-direct-read cannot be combined with --connection-epoch".to_owned(),
            );
        }
        return Ok(CliMode::ProbeDirectRead { path });
    }

    Ok(CliMode::ServeRpc {
        connection_epoch: connection_epoch.unwrap_or_else(ConnectionEpoch::initial),
    })
}

fn parse_epoch(raw: &str) -> Result<ConnectionEpoch, String> {
    let val: u64 = raw
        .parse()
        .map_err(|error| format!("invalid --connection-epoch `{raw}`: {error}"))?;
    if val == 0 {
        return Err("--connection-epoch must be >= 1".to_owned());
    }
    Ok(ConnectionEpoch::new(val))
}

#[expect(
    clippy::print_stdout,
    reason = "probe mode prints its result and exits without serving RPC"
)]
fn run_probe_direct_read(path: &str) -> ExitCode {
    match std::fs::read_to_string(path) {
        Ok(content) => {
            println!("DIRECT_READ_OK:bytes={}", content.len());
            ExitCode::SUCCESS
        }
        Err(err) => {
            let errno = err.raw_os_error().unwrap_or(-1);
            eprintln!(
                "DIRECT_READ_ERR:kind={:?}:errno={}:{err}",
                err.kind(),
                errno
            );
            let code = u8::try_from(errno)
                .ok()
                .filter(|&status| (1..=125).contains(&status))
                .unwrap_or(1);
            ExitCode::from(code)
        }
    }
}

fn main() -> ExitCode {
    let mode = match parse_cli_args(env::args()) {
        Ok(parsed) => parsed,
        Err(msg) => {
            eprintln!("oms-tool-files: {msg}");
            return ExitCode::from(2);
        }
    };

    match mode {
        CliMode::ProbeDirectRead { path } => run_probe_direct_read(&path),
        CliMode::ServeRpc { connection_epoch } => {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    eprintln!(
                        "oms-tool-files: failed to build Tokio current_thread runtime: {err}"
                    );
                    return ExitCode::FAILURE;
                }
            };

            let result = rt.block_on(build_rpc_server().serve_stdio(connection_epoch));
            rt.shutdown_timeout(Duration::from_millis(250));

            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("oms-tool-files: RPC server exited with error: {err}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn cli_arg_parsing_handles_defaults_epochs_and_probe() {
        match parse_cli_args(args(&["oms-tool-files"])).unwrap() {
            CliMode::ServeRpc { connection_epoch } => {
                assert_eq!(connection_epoch, ConnectionEpoch::initial());
            }
            CliMode::ProbeDirectRead { .. } => panic!("expected ServeRpc"),
        }

        match parse_cli_args(args(&["oms-tool-files", "--connection-epoch", "9"])).unwrap() {
            CliMode::ServeRpc { connection_epoch } => {
                assert_eq!(connection_epoch, ConnectionEpoch::new(9));
            }
            CliMode::ProbeDirectRead { .. } => panic!("expected ServeRpc"),
        }

        match parse_cli_args(args(&["oms-tool-files", "--connection-epoch=12"])).unwrap() {
            CliMode::ServeRpc { connection_epoch } => {
                assert_eq!(connection_epoch, ConnectionEpoch::new(12));
            }
            CliMode::ProbeDirectRead { .. } => panic!("expected ServeRpc"),
        }

        match parse_cli_args(args(&[
            "oms-tool-files",
            "--probe-direct-read",
            "/etc/hostname",
        ]))
        .unwrap()
        {
            CliMode::ProbeDirectRead { path } => assert_eq!(path, "/etc/hostname"),
            CliMode::ServeRpc { .. } => panic!("expected ProbeDirectRead"),
        }

        assert!(parse_cli_args(args(&["oms-tool-files", "--connection-epoch", "0"])).is_err());
        assert!(parse_cli_args(args(&["oms-tool-files", "--unknown"])).is_err());
        assert!(
            parse_cli_args(args(&[
                "oms-tool-files",
                "--connection-epoch",
                "2",
                "--probe-direct-read",
                "/tmp/x"
            ]))
            .is_err()
        );
    }
}
