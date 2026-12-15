//! Rustc Daemon is an experimental rustc option usable through `-Z daemon`.
//! When this flag is passed, rustc will try to connect via unix socket to an existing rustc process,
//! and forward its compilation config to the daemon. If no such socket exists,
//! the rustc process will make one by forking itself and keep running as a daemon after it finishes compilation.

pub fn invoke_daemon(_config: &rustc_interface::Config) {}
