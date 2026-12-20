// FIXME: This is a complete copy of `cargo/src/cargo/util/read2.rs`
// Consider unify the read2() in libstd, cargo and this to prevent further code duplication.

#[cfg(test)]
mod tests;

use std::io;

use self::imp::read2;

#[derive(Copy, Clone, Debug)]
pub(crate) enum Truncated {
    Yes,
    No,
}

pub(crate) fn read2_abbreviated(
    mut child: std::process::Child,
) -> io::Result<(std::process::Output, Truncated)> {
    let mut stdout = TruncatingOutput::new();
    let mut stderr = TruncatingOutput::new();

    drop(child.stdin.take());
    read2(
        child.stdout.take().unwrap(),
        child.stderr.take().unwrap(),
        &mut |is_stdout, data, _| {
            if is_stdout { &mut stdout } else { &mut stderr }.extend(data);
            data.clear();
        },
    )?;
    let status = child.wait()?;

    let truncated =
        if stdout.truncated() || stderr.truncated() { Truncated::Yes } else { Truncated::No };
    Ok((
        std::process::Output { status, stdout: stdout.into_bytes(), stderr: stderr.into_bytes() },
        truncated,
    ))
}

/// If stdout/stderr exceeds this many `'\n'` characters, stop collecting more of that output.
const MAX_NEWLINES: usize = 5000;

struct TruncatingOutput {
    buf: Vec<u8>,
    n_newlines: usize,
    n_bytes_dropped: usize,
}

impl TruncatingOutput {
    fn new() -> Self {
        TruncatingOutput { buf: vec![], n_newlines: 0, n_bytes_dropped: 0 }
    }

    fn truncated(&self) -> bool {
        self.n_bytes_dropped > 0
    }

    fn extend(&mut self, data: &[u8]) {
        if self.n_newlines >= MAX_NEWLINES || self.truncated() {
            self.n_bytes_dropped = self.n_bytes_dropped.saturating_add(data.len());
            return;
        }

        self.n_newlines += memchr::memchr_iter(b'\n', data).count();
        self.buf.extend_from_slice(data);
    }

    fn into_bytes(mut self) -> Vec<u8> {
        if self.truncated() {
            let head_note =
                format!("<<<<<< TRUNCATED, SHOWING THE FIRST {} LINES >>>>>>\n\n", self.n_newlines);
            let tail_note =
                format!("\n<<<<<< TRUNCATED, DROPPED {} BYTES >>>>>>", self.n_bytes_dropped);
            self.buf.splice(0..0, head_note.into_bytes());
            self.buf.extend_from_slice(tail_note.as_bytes());
        }

        self.buf
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    use std::io::{self, Read};
    use std::process::{ChildStderr, ChildStdout};

    pub(crate) fn read2(
        out_pipe: ChildStdout,
        err_pipe: ChildStderr,
        data: &mut dyn FnMut(bool, &mut Vec<u8>, bool),
    ) -> io::Result<()> {
        let mut buffer = Vec::new();
        out_pipe.read_to_end(&mut buffer)?;
        data(true, &mut buffer, true);
        buffer.clear();
        err_pipe.read_to_end(&mut buffer)?;
        data(false, &mut buffer, true);
        Ok(())
    }
}

#[cfg(unix)]
mod imp {
    use std::io::prelude::*;
    use std::os::unix::prelude::*;
    use std::process::{ChildStderr, ChildStdout};
    use std::{io, mem};

    pub(crate) fn read2(
        mut out_pipe: ChildStdout,
        mut err_pipe: ChildStderr,
        data: &mut dyn FnMut(bool, &mut Vec<u8>, bool),
    ) -> io::Result<()> {
        // FIXME(#139616): justify why this is sound.
        unsafe {
            libc::fcntl(out_pipe.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK);
            libc::fcntl(err_pipe.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK);
        }

        let mut out_done = false;
        let mut err_done = false;
        let mut out = Vec::new();
        let mut err = Vec::new();

        // FIXME(#139616): justify why this is sound.
        let mut fds: [libc::pollfd; 2] = unsafe { mem::zeroed() };
        fds[0].fd = out_pipe.as_raw_fd();
        fds[0].events = libc::POLLIN;
        fds[1].fd = err_pipe.as_raw_fd();
        fds[1].events = libc::POLLIN;
        let mut nfds = 2;
        let mut errfd = 1;

        while nfds > 0 {
            // wait for either pipe to become readable using `select`
            // FIXME(#139616): justify why this is sound.
            let r = unsafe { libc::poll(fds.as_mut_ptr(), nfds, -1) };
            if r == -1 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }

            // Read as much as we can from each pipe, ignoring EWOULDBLOCK or
            // EAGAIN. If we hit EOF, then this will happen because the underlying
            // reader will return Ok(0), in which case we'll see `Ok` ourselves. In
            // this case we flip the other fd back into blocking mode and read
            // whatever's leftover on that file descriptor.
            let handle = |res: io::Result<_>| match res {
                Ok(_) => Ok(true),
                Err(e) => {
                    if e.kind() == io::ErrorKind::WouldBlock {
                        Ok(false)
                    } else {
                        Err(e)
                    }
                }
            };
            if !err_done && fds[errfd].revents != 0 && handle(err_pipe.read_to_end(&mut err))? {
                err_done = true;
                nfds -= 1;
            }
            data(false, &mut err, err_done);
            if !out_done && fds[0].revents != 0 && handle(out_pipe.read_to_end(&mut out))? {
                out_done = true;
                fds[0].fd = err_pipe.as_raw_fd();
                errfd = 0;
                nfds -= 1;
            }
            data(true, &mut out, out_done);
        }
        Ok(())
    }
}

#[cfg(windows)]
mod imp {
    use std::os::windows::prelude::*;
    use std::process::{ChildStderr, ChildStdout};
    use std::{io, slice};

    use miow::Overlapped;
    use miow::iocp::{CompletionPort, CompletionStatus};
    use miow::pipe::NamedPipe;
    use windows::Win32::Foundation::ERROR_BROKEN_PIPE;

    struct Pipe<'a> {
        dst: &'a mut Vec<u8>,
        overlapped: Overlapped,
        pipe: NamedPipe,
        done: bool,
    }

    pub(crate) fn read2(
        out_pipe: ChildStdout,
        err_pipe: ChildStderr,
        data: &mut dyn FnMut(bool, &mut Vec<u8>, bool),
    ) -> io::Result<()> {
        let mut out = Vec::new();
        let mut err = Vec::new();

        let port = CompletionPort::new(1)?;
        port.add_handle(0, &out_pipe)?;
        port.add_handle(1, &err_pipe)?;

        // FIXME(#139616): justify why this is sound.
        unsafe {
            let mut out_pipe = Pipe::new(out_pipe, &mut out);
            let mut err_pipe = Pipe::new(err_pipe, &mut err);

            out_pipe.read()?;
            err_pipe.read()?;

            let mut status = [CompletionStatus::zero(), CompletionStatus::zero()];

            while !out_pipe.done || !err_pipe.done {
                for status in port.get_many(&mut status, None)? {
                    if status.token() == 0 {
                        out_pipe.complete(status);
                        data(true, out_pipe.dst, out_pipe.done);
                        out_pipe.read()?;
                    } else {
                        err_pipe.complete(status);
                        data(false, err_pipe.dst, err_pipe.done);
                        err_pipe.read()?;
                    }
                }
            }

            Ok(())
        }
    }

    impl<'a> Pipe<'a> {
        // FIXME(#139616): document caller contract.
        unsafe fn new<P: IntoRawHandle>(p: P, dst: &'a mut Vec<u8>) -> Pipe<'a> {
            Pipe {
                dst,
                // FIXME(#139616): justify why this is sound.
                pipe: unsafe { NamedPipe::from_raw_handle(p.into_raw_handle()) },
                overlapped: Overlapped::zero(),
                done: false,
            }
        }

        // FIXME(#139616): document caller contract.
        unsafe fn read(&mut self) -> io::Result<()> {
            // FIXME(#139616): justify why this is sound.
            let dst = unsafe { slice_to_end(self.dst) };
            // FIXME(#139616): justify why this is sound.
            match unsafe { self.pipe.read_overlapped(dst, self.overlapped.raw()) } {
                Ok(_) => Ok(()),
                Err(e) => {
                    if e.raw_os_error() == Some(ERROR_BROKEN_PIPE.0 as i32) {
                        self.done = true;
                        Ok(())
                    } else {
                        Err(e)
                    }
                }
            }
        }

        // FIXME(#139616): document caller contract.
        unsafe fn complete(&mut self, status: &CompletionStatus) {
            let prev = self.dst.len();
            // FIXME(#139616): justify why this is sound.
            unsafe { self.dst.set_len(prev + status.bytes_transferred() as usize) };
            if status.bytes_transferred() == 0 {
                self.done = true;
            }
        }
    }

    // FIXME(#139616): document caller contract.
    unsafe fn slice_to_end(v: &mut Vec<u8>) -> &mut [u8] {
        if v.capacity() == 0 {
            v.reserve(16);
        }
        if v.capacity() == v.len() {
            v.reserve(1);
        }
        // FIXME(#139616): justify why this is sound.
        unsafe {
            slice::from_raw_parts_mut(
                v.as_mut_ptr().offset(v.len() as isize),
                v.capacity() - v.len(),
            )
        }
    }
}
