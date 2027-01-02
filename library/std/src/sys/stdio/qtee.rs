use crate::cell::RefCell;
use crate::io;

/// [cmnlib_log.c](https://ssg-dev-02.qualcomm.com/source/xref/ssg.tz.1.0/securemsm/trustzone/qsapps/libs/cmnlib/services/src/cmnlib_log.c#85)
///
/// ```c
/// #define QSEE_PRINTF_BUF_MAX 160
/// #define PREFIX_LEN 40
/// #define USER_MSG_LEN (QSEE_PRINTF_BUF_MAX - PREFIX_LEN)
/// ```
const QSEE_PRINTF_BUF_MAX: usize = 120;

struct QseeLogger {
    buf: [u8; QSEE_PRINTF_BUF_MAX],
    offset: usize,
}

thread_local! {
    /// Logs to `qsee_log`. This is also a single-threaded implementation of `qsee_log`. This
    /// completely assumes that there will never be a race between stdout and stderr etc. Async
    /// code isn't affected by this.
    static GLOBAL_LOGGER: RefCell<QseeLogger> = const {
        RefCell::new(QseeLogger::new())
    };
}

impl QseeLogger {
    const fn new() -> Self {
        Self { buf: [0u8; QSEE_PRINTF_BUF_MAX], offset: 0 }
    }

    /// Optimizer doesn't recognize the range of self.offset is from
    /// 0 to [`QSEE_PRINTF_BUF_MAX`] - 1
    #[inline]
    fn write_unchecked(&mut self, c: u8) {
        debug_assert!(self.offset < self.buf.len());
        unsafe {
            *self.buf.get_unchecked_mut(self.offset) = c;
        }
    }
}

impl io::Write for QseeLogger {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        for &c in buf {
            if c == b'\n' || self.offset >= QSEE_PRINTF_BUF_MAX - 1 {
                self.flush().unwrap();
            }

            if c != b'\n' {
                self.write_unchecked(c);
                self.offset += 1;
            }
        }

        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.write_unchecked(b'\0');

        // Safety: This is fine because of the null-ending inserted before this.
        unsafe { libc::qsee_printf("%s\0".as_ptr().cast(), self.buf.as_ptr()) }
        self.offset = 0;
        Ok(())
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
    fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
        Ok(0)
    }
}

impl Stdout {
    pub const fn new() -> Stdout {
        Stdout
    }
}

impl io::Write for Stdout {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        GLOBAL_LOGGER.with_borrow_mut(|l| l.write(buf))
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        GLOBAL_LOGGER.with_borrow_mut(io::Write::flush)
    }
}

impl Stderr {
    pub const fn new() -> Stderr {
        Stderr
    }
}

impl io::Write for Stderr {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        GLOBAL_LOGGER.with_borrow_mut(|l| l.write(buf))
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        GLOBAL_LOGGER.with_borrow_mut(io::Write::flush)
    }
}

pub const STDIN_BUF_SIZE: usize = 0;

pub fn is_ebadf(_err: &io::Error) -> bool {
    true
}

pub fn panic_output() -> Option<impl io::Write> {
    Some(Stderr::new())
}
