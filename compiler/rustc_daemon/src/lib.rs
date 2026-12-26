//! Rustc Daemon is an experimental rustc option usable through `-Z daemon`.
//! When this flag is passed, rustc will try to connect via unix socket to an existing rustc process,
//! and forward its compilation config to the daemon. If no such socket exists,
//! the rustc process will make one by forking itself and keep running as a daemon after it finishes compilation.

#![allow(unused_features, reason = "stdio_swap is only used on unix")]
#![feature(stdio_swap)]

mod client;
mod command;
mod fork;
mod host;
mod socket;

use std::env::temp_dir;
use std::io::ErrorKind;
use std::sync::atomic::AtomicBool;
use std::{fs, mem};

use rustc_interface::Config;
use rustc_session::EarlyDiagCtxt;
use rustc_session::config::DaemonOption;

use crate::client::DaemonClient;
use crate::command::DaemonCommand;
use crate::fork::ForkResult;
use crate::host::DaemonHost;
use crate::socket::{Listener, Stream};

/// This is the external API of this crate, it will perform the action dictated by the `DaemonOption` passed.
/// This function will ensure that the `Config` passed in will be executed through the passed `spawn_job`.
/// After this function returns, the process should terminate.
pub fn run(
    option: DaemonOption,
    config: Config,
    args: &[String],
    dcx: &mut EarlyDiagCtxt,
    using_internal_features: &'static AtomicBool,
    spawn_job: impl FnMut(Config),
) {
    if cfg!(not(unix)) {
        dcx.early_fatal("`-Z daemon` currently only works on unix systems");
    }

    let command = DaemonCommand::new(option, &config, args, dcx);

    // FIXME: we need to make this dependent on at least the rustc version
    // preferably also the crate being compiled
    let daemon_path = temp_dir().join(".rustc_daemon");

    enum DaemonOrClient {
        Daemon(DaemonHost),
        Client(DaemonClient),
    }

    // Try to become the daemon host by binding,
    // if this fails because there already is a daemon (AddrInUse), connect to it instead
    let daemon = match Listener::bind(&daemon_path) {
        Ok(listener) => {
            let host = DaemonHost { daemon_path: daemon_path.clone(), listener };
            if let DaemonCommand::Kill = &command {
                // If we're tbe host and the command is kill, then
                // there's no point starting the daemon just to stop it
                return;
            }
            DaemonOrClient::Daemon(host)
        }
        Err(err) if err.kind() == ErrorKind::AddrInUse => match Stream::connect(&daemon_path) {
            Ok(stream) => DaemonOrClient::Client(DaemonClient { stream }),
            Err(err) if err.kind() == ErrorKind::ConnectionRefused => {
                // The daemon file exists, but the daemon is not responsive
                // it most likely was killed without cleaning up the file.
                // We remove the file and become the daemon.
                //
                // FIXME: In theory there is a race condition here, another process could have removed the file
                // and hosted the daemon in the meantime, and us removing the file would mean there would be two
                // daemon processes running. This could be fixed using a lockfile, but given how experimental
                // the daemon still is this is not worth the implementation complexity. In well-behaving processes.
                // this shouldn't really happen anyways as the daemon removes the file on drop.
                if let Err(err) = fs::remove_file(&daemon_path) {
                    dcx.early_fatal(format!(
                        "rustc daemon is unresponsive, but failed to remove its file: {err}"
                    ))
                }
                let listener = match Listener::bind(&daemon_path) {
                    Ok(listener) => listener,
                    Err(err) => {
                        dcx.early_fatal(format!("rustc daemon is unresponsive, but failed to bind after removing its file: {err}"))
                    }
                };
                DaemonOrClient::Daemon(DaemonHost { daemon_path: daemon_path.clone(), listener })
            }
            Err(err) => dcx.early_fatal(format!("failed to connect to daemon: {err}")),
        },
        Err(err) => dcx.early_fatal(format!("failed to host daemon: {err}")),
    };

    match daemon {
        DaemonOrClient::Daemon(host) => match fork::fork() {
            ForkResult::Daemon => host.serve(using_internal_features, dcx, spawn_job),
            ForkResult::Client => {
                // We're in the client fork, we should not run the drop impl of the daemon
                // as that would remove the daemon socket
                mem::forget(host);

                let stream = match Stream::connect(&daemon_path) {
                    Ok(stream) => stream,
                    Err(err) => {
                        dcx.early_fatal(format!("failed to connect to owned daemon: {err}"))
                    }
                };
                let client = DaemonClient { stream };
                client.execute(command, dcx);
            }
        },
        DaemonOrClient::Client(client) => {
            client.execute(command, dcx);
        }
    }
}
