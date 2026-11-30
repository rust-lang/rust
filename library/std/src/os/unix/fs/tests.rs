#![cfg(not(skip_unsupported_miri_tests))] // fs API support in Miri is quite spotty

use super::*;

#[test]
fn read_vectored_at() {
    let msg = b"preadv is working!";
    let dir = crate::test_helpers::tmpdir();

    let filename = dir.join("preadv.txt");
    {
        let mut file = fs::File::create(&filename).unwrap();
        file.write_all(msg).unwrap();
    }
    {
        let file = fs::File::open(&filename).unwrap();
        let mut buf0 = [0; 4];
        let mut buf1 = [0; 3];

        let mut iovec = [io::IoSliceMut::new(&mut buf0), io::IoSliceMut::new(&mut buf1)];

        let n = file.read_vectored_at(&mut iovec, 4).unwrap();

        assert!(n == 4 || n == 7);
        assert_eq!(&buf0, b"dv i");

        if n == 7 {
            assert_eq!(&buf1, b"s w");
        }
    }
}

#[test]
fn write_vectored_at() {
    let msg = b"pwritev is not working!";
    let dir = crate::test_helpers::tmpdir();

    let filename = dir.join("preadv.txt");
    {
        let mut file = fs::File::create(&filename).unwrap();
        file.write_all(msg).unwrap();
    }
    let expected = {
        let file = fs::File::options().write(true).open(&filename).unwrap();
        let buf0 = b"    ";
        let buf1 = b"great  ";

        let iovec = [io::IoSlice::new(buf0), io::IoSlice::new(buf1)];

        let n = file.write_vectored_at(&iovec, 11).unwrap();

        assert!(n == 4 || n == 11);

        if n == 4 { b"pwritev is     working!" } else { b"pwritev is     great  !" }
    };

    let content = fs::read(&filename).unwrap();
    assert_eq!(&content, expected);
}

#[test]
fn read_buf_exact_at_interrupted() {
    struct InterruptOnce(crate::cell::Cell<bool>);

    impl FileExt for InterruptOnce {
        fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
            if self.0.replace(false) {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let data = &b"pread is working!"[offset as usize..];
            let n = buf.len().min(data.len());
            buf[..n].copy_from_slice(&data[..n]);
            Ok(n)
        }

        fn write_at(&self, _buf: &[u8], _offset: u64) -> io::Result<usize> {
            unimplemented!()
        }
    }

    let file = InterruptOnce(crate::cell::Cell::new(true));
    let mut buf = [0; 10];
    let mut buf = io::BorrowedBuf::from(buf.as_mut_slice());
    file.read_buf_exact_at(buf.unfilled(), 6).unwrap();
    assert_eq!(buf.filled(), b"is working");
}

#[test]
fn test_mkfifo() {
    let tmp_dir = crate::test_helpers::tmpdir();

    let fifo = tmp_dir.path().join("fifo");

    mkfifo(&fifo, Permissions::from_mode(0o774)).unwrap();

    let mut wx = fs::File::options().read(true).write(true).open(&fifo).unwrap();
    let mut rx = fs::File::open(fifo).unwrap();

    wx.write_all(b"hello, world!").unwrap();
    drop(wx);

    let mut s = String::new();
    rx.read_to_string(&mut s).unwrap();

    assert_eq!(s, "hello, world!");
}

fn is_nonblocking(file: &fs::File) -> bool {
    // SAFETY: `file` keeps the descriptor open, and `F_GETFL` only reads its flags.
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    assert_ne!(flags, -1, "fcntl(F_GETFL) failed: {}", io::Error::last_os_error());
    flags & libc::O_NONBLOCK != 0
}

#[test]
fn file_set_nonblocking() {
    let (reader, mut writer) = io::pipe().unwrap();
    let mut reader = fs::File::from(crate::os::fd::OwnedFd::from(reader));
    assert!(!is_nonblocking(&reader));

    reader.set_nonblocking(true).unwrap();
    assert!(is_nonblocking(&reader));

    // The write end is still open, so an empty pipe reports `WouldBlock` rather than EOF.
    let mut buf = [0; 8];
    assert_eq!(reader.read(&mut buf).unwrap_err().kind(), io::ErrorKind::WouldBlock);

    writer.write_all(b"hello").unwrap();
    assert_eq!(reader.read(&mut buf).unwrap(), 5);
    assert_eq!(&buf[..5], b"hello");

    reader.set_nonblocking(false).unwrap();
    assert!(!is_nonblocking(&reader));
}

#[test]
fn open_options_nonblocking() {
    let tmp_dir = crate::test_helpers::tmpdir();
    let fifo = tmp_dir.path().join("fifo");
    mkfifo(&fifo, Permissions::from_mode(0o600)).unwrap();

    // With no reader, a nonblocking write-only open fails instead of waiting for one.
    assert!(fs::File::options().write(true).nonblocking(true).open(&fifo).is_err());

    // A blocking read-only open would wait here for a writer.
    let mut rx = fs::File::options().read(true).nonblocking(true).open(&fifo).unwrap();
    assert!(is_nonblocking(&rx));

    // A reader now exists, so this blocking open returns immediately.
    let mut wx = fs::File::options().write(true).open(&fifo).unwrap();
    assert!(!is_nonblocking(&wx));

    let mut buf = [0; 8];
    assert_eq!(rx.read(&mut buf).unwrap_err().kind(), io::ErrorKind::WouldBlock);

    wx.write_all(b"hello").unwrap();
    assert_eq!(rx.read(&mut buf).unwrap(), 5);
    assert_eq!(&buf[..5], b"hello");
}

#[test]
fn open_options_nonblocking_false() {
    let tmp_dir = crate::test_helpers::tmpdir();
    let path = tmp_dir.path().join("file");
    let file = fs::File::options()
        .write(true)
        .create(true)
        .nonblocking(true)
        .nonblocking(false)
        .open(&path)
        .unwrap();
    assert!(!is_nonblocking(&file));
}

#[test]
fn open_options_ext_nonblocking_default_impl() {
    #[derive(Default)]
    struct Options(i32);

    impl OpenOptionsExt for Options {
        fn mode(&mut self, _mode: u32) -> &mut Self {
            self
        }

        fn custom_flags(&mut self, flags: i32) -> &mut Self {
            self.0 = flags;
            self
        }
    }

    assert_eq!(Options::default().nonblocking(false).0, 0);
    assert_eq!(Options::default().nonblocking(true).0, libc::O_NONBLOCK);
}

#[test]
fn file_ext_set_nonblocking_default_impl() {
    struct NotAFile;

    impl FileExt for NotAFile {
        fn read_at(&self, _buf: &mut [u8], _offset: u64) -> io::Result<usize> {
            unimplemented!()
        }

        fn write_at(&self, _buf: &[u8], _offset: u64) -> io::Result<usize> {
            unimplemented!()
        }
    }

    assert_eq!(NotAFile.set_nonblocking(true).unwrap_err().kind(), io::ErrorKind::Unsupported);
}
