use crate::io;

const TTY_STDIN_CHANNEL: u32 = 0;
const TTY_STDOUT_CHANNEL: u32 = 0;
const TTY_STDERR_CHANNEL: u32 = 1;

fn tty_read(buf: &mut [u8]) -> io::Result<usize> {
    if buf.is_empty() {
        return Ok(0);
    }

    let len = buf.len().min(u32::MAX as usize) as u32;
    let mut read_len: u32 = 0;
    let ret = unsafe {
        ps3_sys::raw::sys_tty_read(TTY_STDIN_CHANNEL, buf.as_mut_ptr(), len, &mut read_len)
    };

    if ret == ps3_sys::error::CELL_OK {
        Ok(read_len as usize)
    } else {
        Err(io::Error::from_raw_os_error(ret))
    }
}

fn tty_write(channel: u32, buf: &[u8]) -> io::Result<usize> {
    if buf.is_empty() {
        return Ok(0);
    }

    let len = buf.len().min(u32::MAX as usize) as u32;
    let mut written: u32 = 0;
    let ret = unsafe { ps3_sys::raw::sys_tty_write(channel, buf.as_ptr(), len, &mut written) };

    if ret == ps3_sys::error::CELL_OK {
        Ok(written as usize)
    } else {
        Err(io::Error::from_raw_os_error(ret))
    }
}

pub struct Stdin;
pub struct Stdout;
pub struct Stderr;

impl Stdin {
    pub const fn new() -> Stdin {
        Stdin
    }
}

impl io::Read for Stdin {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        tty_read(buf)
    }
}

impl Stdout {
    pub const fn new() -> Stdout {
        Stdout
    }
}

impl io::Write for Stdout {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        tty_write(TTY_STDOUT_CHANNEL, buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Stderr {
    pub const fn new() -> Stderr {
        Stderr
    }
}

impl io::Write for Stderr {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        tty_write(TTY_STDERR_CHANNEL, buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub const STDIN_BUF_SIZE: usize = 0;

pub fn is_ebadf(err: &io::Error) -> bool {
    err.raw_os_error() == Some(ps3_sys::error::CELL_EBADF)
}

pub fn panic_output() -> Option<impl io::Write> {
    Some(Stderr::new())
}
