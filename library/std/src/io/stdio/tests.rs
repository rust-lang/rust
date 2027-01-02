use super::*;
use crate::io::{Cursor, Error as IoError, ErrorKind};
use crate::panic::{RefUnwindSafe, UnwindSafe};
use crate::sync::mpsc::sync_channel;
use crate::thread;

#[test]
fn stdout_unwind_safe() {
    assert_unwind_safe::<Stdout>();
}
#[test]
fn stdoutlock_unwind_safe() {
    assert_unwind_safe::<StdoutLock<'_>>();
    assert_unwind_safe::<StdoutLock<'static>>();
}
#[test]
fn stderr_unwind_safe() {
    assert_unwind_safe::<Stderr>();
}
#[test]
fn stderrlock_unwind_safe() {
    assert_unwind_safe::<StderrLock<'_>>();
    assert_unwind_safe::<StderrLock<'static>>();
}

fn assert_unwind_safe<T: UnwindSafe + RefUnwindSafe>() {}

#[test]
#[cfg_attr(any(target_os = "emscripten", target_os = "wasi"), ignore)] // no threads
fn panic_doesnt_poison() {
    thread::spawn(|| {
        let _a = stdin();
        let _a = _a.lock();
        let _a = stdout();
        let _a = _a.lock();
        let _a = stderr();
        let _a = _a.lock();
        panic!();
    })
    .join()
    .unwrap_err();

    let _a = stdin();
    let _a = _a.lock();
    let _a = stdout();
    let _a = _a.lock();
    let _a = stderr();
    let _a = _a.lock();
}

#[test]
#[cfg_attr(any(target_os = "emscripten", target_os = "wasi"), ignore)] // no threads
fn test_lock_stderr() {
    test_lock(stderr, || stderr().lock());
}
#[test]
#[cfg_attr(any(target_os = "emscripten", target_os = "wasi"), ignore)] // no threads
fn test_lock_stdin() {
    test_lock(stdin, || stdin().lock());
}
#[test]
#[cfg_attr(any(target_os = "emscripten", target_os = "wasi"), ignore)] // no threads
fn test_lock_stdout() {
    test_lock(stdout, || stdout().lock());
}

// Helper trait to make lock testing function generic.
trait Stdio<'a>: 'static
where
    Self::Lock: 'a,
{
    type Lock;
    fn lock(&'a self) -> Self::Lock;
}
impl<'a> Stdio<'a> for Stderr {
    type Lock = StderrLock<'a>;
    fn lock(&'a self) -> StderrLock<'a> {
        self.lock()
    }
}
impl<'a> Stdio<'a> for Stdin {
    type Lock = StdinLock<'a>;
    fn lock(&'a self) -> StdinLock<'a> {
        self.lock()
    }
}
impl<'a> Stdio<'a> for Stdout {
    type Lock = StdoutLock<'a>;
    fn lock(&'a self) -> StdoutLock<'a> {
        self.lock()
    }
}

// Helper trait to make lock testing function generic.
trait StdioOwnedLock: 'static {}
impl StdioOwnedLock for StderrLock<'static> {}
impl StdioOwnedLock for StdinLock<'static> {}
impl StdioOwnedLock for StdoutLock<'static> {}

// Tests locking on stdio handles by starting two threads and checking that
// they block each other appropriately.
fn test_lock<T, U>(get_handle: fn() -> T, get_locked: fn() -> U)
where
    T: for<'a> Stdio<'a>,
    U: StdioOwnedLock,
{
    // State enum to track different phases of the test, primarily when
    // each lock is acquired and released.
    #[derive(Debug, PartialEq)]
    enum State {
        Start1,
        Acquire1,
        Start2,
        Release1,
        Acquire2,
        Release2,
    }
    use State::*;
    // Logging vector to be checked to make sure lock acquisitions and
    // releases happened in the correct order.
    let log = Arc::new(Mutex::new(Vec::new()));
    let ((tx1, rx1), (tx2, rx2)) = (sync_channel(0), sync_channel(0));
    let th1 = {
        let (log, tx) = (Arc::clone(&log), tx1);
        thread::spawn(move || {
            log.lock().unwrap().push(Start1);
            let handle = get_handle();
            {
                let locked = handle.lock();
                log.lock().unwrap().push(Acquire1);
                tx.send(Acquire1).unwrap(); // notify of acquisition
                tx.send(Release1).unwrap(); // wait for release command
                log.lock().unwrap().push(Release1);
            }
            tx.send(Acquire1).unwrap(); // wait for th2 acquire
            {
                let locked = handle.lock();
                log.lock().unwrap().push(Acquire1);
            }
            log.lock().unwrap().push(Release1);
        })
    };
    let th2 = {
        let (log, tx) = (Arc::clone(&log), tx2);
        thread::spawn(move || {
            tx.send(Start2).unwrap(); // wait for start command
            let locked = get_locked();
            log.lock().unwrap().push(Acquire2);
            tx.send(Acquire2).unwrap(); // notify of acquisition
            tx.send(Release2).unwrap(); // wait for release command
            log.lock().unwrap().push(Release2);
        })
    };
    assert_eq!(rx1.recv().unwrap(), Acquire1); // wait for th1 acquire
    log.lock().unwrap().push(Start2);
    assert_eq!(rx2.recv().unwrap(), Start2); // block th2
    assert_eq!(rx1.recv().unwrap(), Release1); // release th1
    assert_eq!(rx2.recv().unwrap(), Acquire2); // wait for th2 acquire
    assert_eq!(rx1.recv().unwrap(), Acquire1); // block th1
    assert_eq!(rx2.recv().unwrap(), Release2); // release th2
    th2.join().unwrap();
    th1.join().unwrap();
    assert_eq!(
        *log.lock().unwrap(),
        [Start1, Acquire1, Start2, Release1, Acquire2, Release2, Acquire1, Release1]
    );
}

/// Reads one line.
fn read<T: FromStr>(reader: &mut (impl BufRead + ?Sized)) -> Result<T, ParseLineError<T::Err>> {
    read_line_parsed(reader)
}

/// Basic test reading an integer
#[test]
fn parse_line_integer() {
    let mut reader = Cursor::new("42\n");
    let res: Result<i32, _> = read(&mut reader);
    assert_eq!(res.unwrap(), 42);
}

/// EOF immediately (0 bytes read)
#[test]
fn parse_line_eof() {
    let mut reader = Cursor::new("");
    let res: Result<i32, _> = read(&mut reader);
    assert!(matches!(res, Err(ParseLineError::Eof)));
}

/// Parse error: not an integer
#[test]
fn parse_line_parse_error() {
    let mut reader = Cursor::new("not an int\n");
    let res: Result<i32, _> = read(&mut reader);
    assert!(matches!(res, Err(ParseLineError::Parse(_))));
}

/// Reading a standard string
#[test]
fn parse_line_string() {
    let mut reader = Cursor::new("hello world\r\n");
    let res: Result<String, _> = read(&mut reader);
    assert_eq!(res.unwrap(), "hello world");
}

/// Multiple lines: read first line (valid), then second line (valid)
#[test]
fn parse_line_multiple_lines_valid() {
    let mut reader = Cursor::new("123\n456\n");
    // Read first line
    let first: i32 = read(&mut reader).unwrap();
    assert_eq!(first, 123);

    // Read second line
    let second: i32 = read(&mut reader).unwrap();
    assert_eq!(second, 456);
}

/// Multiple lines: read first line (valid), second line (invalid parse), third line (EOF)
#[test]
fn parse_line_multiple_lines_parse_error_then_eof() {
    let mut reader = Cursor::new("42\nnotanint\n");
    // Read first line
    let first: i32 = read(&mut reader).unwrap();
    assert_eq!(first, 42);

    // Read second line: parse error
    let second = read::<i32>(&mut reader);
    assert!(matches!(second, Err(ParseLineError::Parse(_))));

    // Next read is EOF (because we've consumed all input)
    let third = read::<i32>(&mut reader);
    assert!(matches!(third, Err(ParseLineError::Eof)));
}

/// A blank line trims to an empty string, which is not a `u32`, so the next read is a parse error
#[test]
fn parse_line_blank_line_is_empty_not_eof() {
    let mut reader = Cursor::new("\n   \n \t\n");
    assert_eq!(read::<String>(&mut reader).unwrap(), "");
    match read::<u32>(&mut reader) {
        Err(ParseLineError::Parse(err)) => {
            assert_eq!(*err.kind(), crate::num::IntErrorKind::Empty)
        }
        other => panic!("expected Parse(Empty), got {other:?}"),
    }
    assert_eq!(read::<String>(&mut reader).unwrap(), "");
    assert!(matches!(read::<u32>(&mut reader), Err(ParseLineError::Eof)));
}

/// Check that `parse_line` behaves the same as `read_line` followed by `trim` and `from_str`
#[test]
fn parse_line_matches_read_line_then_trim() {
    let inputs: &[&'static [u8]] = &[
        b"",
        b"\n",
        b"   \n",
        b"42",
        b" 42 \r\n",
        b"\t7\t\n",
        b"abc\r",
        b"\r\n\r\n",
        b"\xff\n5\n",
        b"1\n2\n3",
        " keep \n\u{a0}x\u{a0}\n".as_bytes(),
    ];
    fn outcome(res: Result<String, ParseLineError<crate::convert::Infallible>>) -> String {
        match res {
            Ok(s) => format!("Ok({s:?})"),
            Err(ParseLineError::Io(err)) => format!("Io({:?}, {err})", err.kind()),
            Err(ParseLineError::Parse(never)) => match never {},
            Err(ParseLineError::Eof) => "Eof".to_owned(),
        }
    }
    // The documented rule, spelled out with `read_line`.
    fn expected(reader: &mut impl BufRead) -> String {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => "Eof".to_owned(),
            Ok(_) => format!("Ok({:?})", line.trim()),
            Err(err) => format!("Io({:?}, {err})", err.kind()),
        }
    }
    for &input in inputs {
        let mut reference = Cursor::new(input);
        let want: Vec<String> = (0..5).map(|_| expected(&mut reference)).collect();

        let mut whole = Cursor::new(input);
        let got: Vec<String> = (0..5).map(|_| outcome(read(&mut whole))).collect();
        assert_eq!(got, want, "whole buffer, input {input:?}");

        for cap in [1, 3, 4, 64] {
            let mut small = io::BufReader::with_capacity(cap, Cursor::new(input));
            let got: Vec<String> = (0..5).map(|_| outcome(read(&mut small))).collect();
            assert_eq!(got, want, "capacity {cap}, input {input:?}");
        }
    }
}

/// Surrounding whitespace is trimmed for every type, strings included
#[test]
fn parse_line_trims_every_type() {
    let mut reader = Cursor::new(" 42 \r\n  keep  \n");
    assert_eq!(read::<i32>(&mut reader).unwrap(), 42);
    assert_eq!(read::<String>(&mut reader).unwrap(), "keep");
}

/// Each message appears once in an error chain (Display or source, never both)
#[test]
fn parse_line_error_display_and_source() {
    let parse = read::<i32>(&mut Cursor::new("x\n")).unwrap_err();
    assert_eq!(parse.to_string(), "failed to parse input: invalid digit found in string");
    assert!(parse.source().is_none());

    let io = ParseLineError::<crate::num::ParseIntError>::Io(IoError::other("boom"));
    assert_eq!(io.to_string(), "I/O error while getting input");
    assert_eq!(io.source().unwrap().to_string(), "boom");
}

/// Check that a custom `Read` implementation that returns an error triggers `ParseLineError::Io`.
#[test]
fn parse_line_io_error() {
    struct ErrorReader;

    impl BufRead for ErrorReader {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            // Force an I/O error
            Err(IoError::other("Simulated I/O failure"))
        }
        fn consume(&mut self, _amt: usize) {}
    }

    // We only need `read_line` to fail:
    impl io::Read for ErrorReader {
        fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
            Err(IoError::other("Simulated I/O failure"))
        }
    }

    let mut reader = ErrorReader;
    let res: Result<String, _> = read(&mut reader);
    assert!(matches!(res, Err(ParseLineError::Io(_))));
}

/// The line is trimmed, so `\r\n`, a lone `\r` and other whitespace at the ends all go
#[test]
fn parse_line_line_endings_are_trimmed() {
    for input in ["abc\n", "abc\r\n", "abc", "abc\r", "abc\r\r\n", " abc \n"] {
        let got: String = read(&mut Cursor::new(input)).unwrap();
        assert_eq!(got, "abc", "input {input:?}");
    }
    // Whitespace inside the line is kept.
    assert_eq!(read::<String>(&mut Cursor::new("a\rb\n")).unwrap(), "a\rb");
    assert_eq!(read::<String>(&mut Cursor::new("\r\n")).unwrap(), "");
}

/// A last line with no newline still parses, and the read after it is `Eof`
#[test]
fn parse_line_last_line_without_newline_then_eof() {
    let mut reader = Cursor::new("1\n42");
    assert_eq!(read::<i32>(&mut reader).unwrap(), 1);
    assert_eq!(read::<i32>(&mut reader).unwrap(), 42);
    assert!(matches!(read::<i32>(&mut reader), Err(ParseLineError::Eof)));
}

/// `from_str` runs exactly once per read, always on the trimmed line
#[test]
fn parse_line_parses_once_on_trimmed_line() {
    use crate::cell::RefCell;

    thread_local! {
        static SEEN: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    #[derive(Debug)]
    struct Record;

    impl FromStr for Record {
        type Err = ();

        fn from_str(s: &str) -> Result<Self, Self::Err> {
            SEEN.with(|seen| seen.borrow_mut().push(s.to_owned()));
            if s == "x" { Ok(Record) } else { Err(()) }
        }
    }

    // Returns whether the line parsed, and every string `from_str` was given.
    let parse = |input: &str| {
        SEEN.with(|seen| seen.borrow_mut().clear());
        let parsed = read::<Record>(&mut Cursor::new(input)).is_ok();
        (parsed, SEEN.with(|seen| seen.borrow().clone()))
    };

    assert_eq!(parse("x\n"), (true, vec!["x".to_owned()]));
    assert_eq!(parse(" x \n"), (true, vec!["x".to_owned()]));
    assert_eq!(parse("y\n"), (false, vec!["y".to_owned()]));
    assert_eq!(parse(" y \r\n"), (false, vec!["y".to_owned()]));
}

/// A lone space trims to an empty string, which is not a `char`
#[test]
fn parse_line_lone_space_as_char_is_parse_error() {
    let Err(ParseLineError::Parse(err)) = read::<char>(&mut Cursor::new(" \n")) else {
        panic!("expected a parse error");
    };
    assert_eq!(err, "".parse::<char>().unwrap_err());
    assert_eq!(read::<char>(&mut Cursor::new("  y \n")).unwrap(), 'y');
}

/// Trimming is `str::trim`, so Unicode whitespace such as a no-break space is removed too
#[test]
fn parse_line_trims_unicode_whitespace() {
    let mut reader = Cursor::new("\u{a0}42\u{2003}\n");
    assert_eq!(read::<i32>(&mut reader).unwrap(), 42);
}

/// A line that is not valid UTF-8 is an I/O error, and the next line still reads
#[test]
fn parse_line_invalid_utf8_is_io_error() {
    let mut reader = Cursor::new(b"\xff\n42\n".to_vec());
    match read::<String>(&mut reader) {
        Err(ParseLineError::Io(err)) => assert_eq!(err.kind(), ErrorKind::InvalidData),
        other => panic!("expected an I/O error, got {other:?}"),
    }
    assert_eq!(read::<i32>(&mut reader).unwrap(), 42);
}

/// `?` converts each variant into an `io::Error` in a function returning `io::Result`
#[test]
fn parse_line_question_mark_into_io_error() {
    fn read_io(input: &str) -> io::Result<i32> {
        Ok(read::<i32>(&mut Cursor::new(input))?)
    }

    assert_eq!(read_io("5\n").unwrap(), 5);

    let parse = read_io("abc\n").unwrap_err();
    assert_eq!(parse.kind(), ErrorKind::InvalidData);
    let inner = parse.get_ref().unwrap();
    assert!(inner.is::<crate::num::ParseIntError>());
    assert_eq!(inner.to_string(), "invalid digit found in string");

    assert_eq!(read_io("").unwrap_err().kind(), ErrorKind::UnexpectedEof);

    let original = IoError::new(ErrorKind::BrokenPipe, "closed");
    let converted: io::Error = ParseLineError::<crate::num::ParseIntError>::Io(original).into();
    assert_eq!(converted.kind(), ErrorKind::BrokenPipe);
    assert_eq!(converted.to_string(), "closed");
}

/// Hands out its input in fixed pieces, one per `read`, like a pipe written in parts
struct Chunked(Vec<&'static [u8]>);

impl io::Read for Chunked {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.0.is_empty() {
            return Ok(0);
        }
        let chunk = self.0.remove(0);
        buf[..chunk.len()].copy_from_slice(chunk);
        Ok(chunk.len())
    }
}

/// A 4-byte buffer cannot hold most lines, so reads go through the `String` fallback
#[test]
fn parse_line_small_buffer_uses_string_path() {
    let mut reader = io::BufReader::with_capacity(4, Cursor::new("12345\n7\n42"));
    assert_eq!(read::<i32>(&mut reader).unwrap(), 12345); // `String` path
    assert_eq!(read::<i32>(&mut reader).unwrap(), 7); // buffer path
    assert_eq!(read::<i32>(&mut reader).unwrap(), 42); // `String` path, no newline
    assert!(matches!(read::<i32>(&mut reader), Err(ParseLineError::Eof)));
}

/// A line far longer than the buffer still reads whole
#[test]
fn parse_line_line_longer_than_buffer() {
    let input = format!("{}42{}\n7\n", " ".repeat(10_000), " ".repeat(10_000));
    let mut reader = io::BufReader::with_capacity(16, Cursor::new(input));
    assert_eq!(read::<i32>(&mut reader).unwrap(), 42);
    assert_eq!(read::<i32>(&mut reader).unwrap(), 7);
    assert!(matches!(read::<i32>(&mut reader), Err(ParseLineError::Eof)));
}

/// A line that arrives in two reads is completed by the fallback
#[test]
fn parse_line_line_arriving_in_two_reads() {
    let mut reader = io::BufReader::new(Chunked(vec![b"12", b"34\n", b"5\n"]));
    assert_eq!(read::<i32>(&mut reader).unwrap(), 1234);
    assert_eq!(read::<i32>(&mut reader).unwrap(), 5);
    assert!(matches!(read::<i32>(&mut reader), Err(ParseLineError::Eof)));
}

/// Invalid UTF-8 gives the same error kind and message on both paths
#[test]
fn parse_line_invalid_utf8_matches_read_line() {
    let mut line = String::new();
    let expected = Cursor::new(b"\xff\n").read_line(&mut line).unwrap_err();

    let Err(ParseLineError::Io(got)) = read::<String>(&mut Cursor::new(b"\xff\n")) else {
        panic!("expected an I/O error");
    };
    assert_eq!(got.kind(), expected.kind());
    assert_eq!(got.to_string(), expected.to_string());
}

/// An `Interrupted` error from `fill_buf` is retried, as `read_line` does
#[test]
fn parse_line_interrupted_is_retried() {
    struct InterruptOnce {
        interrupted: bool,
        inner: Cursor<&'static str>,
    }

    impl io::Read for InterruptOnce {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.inner.read(buf)
        }
    }

    impl BufRead for InterruptOnce {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            if !self.interrupted {
                self.interrupted = true;
                return Err(IoError::from(ErrorKind::Interrupted));
            }
            self.inner.fill_buf()
        }
        fn consume(&mut self, amt: usize) {
            self.inner.consume(amt);
        }
    }

    let mut reader = InterruptOnce { interrupted: false, inner: Cursor::new("8\n") };
    assert_eq!(read::<i32>(&mut reader).unwrap(), 8);
}

/// A panic in `from_str` still consumes the line, so the next read gets the next line
#[test]
#[cfg_attr(not(panic = "unwind"), ignore = "test requires unwinding support")]
fn parse_line_panicking_parse_consumes_line() {
    use crate::panic::{AssertUnwindSafe, catch_unwind};

    #[derive(Debug)]
    struct Panics;

    impl FromStr for Panics {
        type Err = ();

        fn from_str(_: &str) -> Result<Self, Self::Err> {
            panic!("from_str panicked");
        }
    }

    // The whole input fits in a `Cursor`'s buffer; the 4-byte `BufReader` does not.
    let mut whole = Cursor::new("boom\n42\n");
    let mut small = io::BufReader::with_capacity(4, Cursor::new("boom\n42\n"));
    let readers: [&mut dyn BufRead; 2] = [&mut whole, &mut small];
    for reader in readers {
        let caught = catch_unwind(AssertUnwindSafe(|| read::<Panics>(reader)));
        assert!(caught.is_err());
        assert_eq!(read::<i32>(reader).unwrap(), 42);
    }
}
