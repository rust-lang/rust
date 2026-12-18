#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) enum ForkResult {
    Client,
    Daemon,
}

#[cfg(unix)]
pub(crate) use unix::*;

#[cfg(unix)]
mod unix {
    use std::os::unix::io::StdioExt;

    use crate::fork::ForkResult;

    pub(crate) fn fork() -> ForkResult {
        // Fork the daemon into a separate process, so the initial process can terminate
        //
        // SAFETY: when `fork` is called, this is very early on in rustc's main function,
        // and no other threads than the main thread are running.
        //
        // Technically, we should make this a safety variant of this function as well, but that would
        // make a bunch of functions unsafe and would be quite ugly
        //
        // FIXME: Instead of forking the process, it might be nicer to `Command::spawn` a completely independent rustc.
        match unsafe { nix::unistd::fork() } {
            Ok(nix::unistd::ForkResult::Parent { .. }) => ForkResult::Client,
            Ok(nix::unistd::ForkResult::Child) => {
                // The daemon should not take the stdio fds from the original process
                //
                // FIXME: instead of throwing away the stdio, we should forward it to the client
                drop(std::io::stdout().take_fd());
                drop(std::io::stderr().take_fd());
                drop(std::io::stdin().take_fd());
                ForkResult::Daemon
            }
            Err(e) => panic!("Failed to fork rustc daemon: {e}"),
        }
    }
}

#[cfg(not(unix))]
pub(crate) use fallback::*;

/// These are a placeholder implementation of unix sockets for non-unix targets
/// We still compile this on unix, because this makes development easier
#[allow(dead_code)]
mod fallback {
    use crate::fork::ForkResult;

    pub(crate) fn fork() -> ForkResult {
        unimplemented!()
    }
}
