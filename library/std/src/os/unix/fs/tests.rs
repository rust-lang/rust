use core::assert_matches;

use super::*;
use crate::byte_str::ByteStr;
use crate::io::Seek;
use crate::test_helpers;

#[test]
fn read_vectored_at() {
    let msg = b"preadv is working!";
    let dir = test_helpers::tmpdir();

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
    let dir = test_helpers::tmpdir();

    let filename = dir.join("preadv.txt");
    {
        let mut file = fs::File::create(&filename).unwrap();
        file.write_all(msg).unwrap();
    }
    let expected = {
        let mut file = fs::File::options().write(true).open(&filename).unwrap();
        let buf0 = b"    ";
        let buf1 = b"great  ";

        let iovec = [io::IoSlice::new(buf0), io::IoSlice::new(buf1)];

        assert_eq!(file.stream_position().unwrap(), 0);
        let n = file.write_vectored_at(&iovec, 11).unwrap();
        assert_eq!(file.stream_position().unwrap(), 0);

        assert!(n == 4 || n == 11);

        if n == 4 { b"pwritev is     working!" } else { b"pwritev is     great  !" }
    };

    let content = fs::read(&filename).unwrap();
    assert_eq!(ByteStr::new(&content), ByteStr::new(expected));
}

#[test]
#[cfg(not(skip_unsupported_miri_tests))] // RWF_NOAPPEND not supported by miri
fn file_test_append_write_at() {
    use crate::io::IoSlice;
    use crate::os::unix::fs::FileExt;

    let use_append = write_at_append_should_work();

    let tmpdir = try_tmpfs_dir();
    let filename = tmpdir.join("file_test_append_write_at.txt");
    let msg = b"it's not working!";
    assert_matches!(fs::write(&filename, &msg), Ok(()));
    let mut f = fs::File::options().write(!use_append).append(use_append).open(&filename).unwrap();
    assert_matches!(f.stream_position(), Ok(0));
    assert_matches!(f.write_at(b"   ", 5), Ok(3));
    assert_matches!(f.stream_position(), Ok(0));

    let content = fs::read(&filename).unwrap();
    assert_eq!(ByteStr::new(&content), ByteStr::new(b"it's     working!"));

    assert_matches!(f.write_vectored_at(&[IoSlice::new(b""), IoSlice::new(b"   ")], 5), Ok(3));
    assert_matches!(f.stream_position(), Ok(0));

    let content = fs::read(&filename).unwrap();
    assert_eq!(ByteStr::new(&content), ByteStr::new(b"it's     working!"));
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
    let tmp_dir = test_helpers::tmpdir();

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
#[cfg(not(skip_unsupported_miri_tests))] // opening files with `O_NONBLOCK` not supported by Miri
fn open_options_nonblocking() {
    let tmp_dir = test_helpers::tmpdir();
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
    let tmp_dir = test_helpers::tmpdir();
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

// Before linux 7.4 RWF_NOAPPEND did not work on overlayfs, it had the broken behavior that it was supposed to fix.
// https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/commit/?id=afa735786a89bde4959db52f20e3579de54ec740
// So we try a tmpfs directory instead. /dev/shm is also available in docker.
#[cfg(not(skip_unsupported_miri_tests))]
fn try_tmpfs_dir() -> test_helpers::TempDir {
    if matches!(fs::exists("/dev/shm"), Ok(true)) {
        test_helpers::tmpdir_in("/dev/shm")
    } else {
        test_helpers::tmpdir()
    }
}

/// Returns true if write_at is expected to work on O_APPEND files.
#[cfg(not(skip_unsupported_miri_tests))]
fn write_at_append_should_work() -> bool {
    #[cfg(target_os = "linux")]
    unsafe {
        use crate::ffi::CStr;
        use crate::mem;

        // SAFETY: the struct is all chars, so zeroing is fine.
        let mut buf: libc::utsname = mem::zeroed();
        if libc::uname(&mut buf) != 0 {
            panic!("uname failed");
        }

        // SAFETY: uname promises to return null-terminated strings
        let release = CStr::from_ptr(buf.release.as_ptr()).to_str().unwrap_or("");

        let mut parts = release.split(".");
        let major = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
        let minor = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);

        // RWF_NOAPPEND was introduced in 6.9
        if (major, minor) >= (6, 9) {
            return true;
        }
    }

    true
}
