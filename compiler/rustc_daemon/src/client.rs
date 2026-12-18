use std::io::{Read, Write};
use std::net::Shutdown;

use rustc_session::EarlyDiagCtxt;

use crate::DaemonCommand;
use crate::socket::Stream;

pub(crate) struct DaemonClient {
    pub stream: Stream,
}

impl DaemonClient {
    /// Will send the command to the daemon, execute it, and wait for it to finish before returning
    pub(crate) fn execute(mut self, cmd: DaemonCommand, dcx: &mut EarlyDiagCtxt) {
        let cmd = serde_json::to_vec(&cmd).expect("can serialize `DaemonCommand` to vec");
        if let Err(e) = self.stream.write_all(&cmd) {
            dcx.early_fatal(format!("failed to write daemon command to socket: {e}"))
        };
        if let Err(e) = self.stream.shutdown(Shutdown::Write) {
            dcx.early_fatal(format!("failed to shutdown daemon socket stream: {e}"))
        }
        if let Err(e) = self.stream.read_to_end(&mut vec![]) {
            dcx.early_fatal(format!("failed read reply from daemon socket stream: {e}"))
        }
    }
}
