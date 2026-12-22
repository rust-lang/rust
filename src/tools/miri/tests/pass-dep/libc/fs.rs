//@ignore-target: windows # libc bits exist, but we don't support them
//@compile-flags: -Zmiri-disable-isolation
//@run-native

// temporary hack until <https://github.com/rust-lang/miri/issues/5406> is fixed.
//@revisions: windows_host unix_host
//@[unix_host] ignore-host: windows
//@[windows_host] only-host: windows

#![feature(is_ok_err_or)]

use std::ffi::{CStr, CString, OsString};
use std::fs::File;
use std::io::Write;
use std::mem::MaybeUninit;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::{env, ptr};

mod fs {
    pub use std::fs::*;
    pub use std::os::unix::fs::*;
}

#[path = "../../utils/mod.rs"]
mod utils;

#[path = "../../utils/libc.rs"]
#[macro_use]
mod libc_utils;
use libc_utils::{errno_check, errno_result, errno_result0};

fn main() {
    test_dup();
    test_dup_stdout_stderr();
    test_fcntl_getfd();
    test_canonicalize_too_long();
    test_rename();
    test_renameat();
    #[cfg(any(target_os = "linux", target_os = "android"))]
    test_renameat2();
    test_mkdir();
    test_rmdir();
    test_unlink();
    test_symlink();
    test_ftruncate::<libc::off_t>(libc::ftruncate);
    #[cfg(target_os = "linux")]
    test_ftruncate::<libc::off64_t>(libc::ftruncate64);
    test_create_read_write();
    test_append_seek_read_write();
    test_read_and_uninit();
    test_open_args(libc::open);
    #[cfg(target_os = "linux")]
    test_open_args(libc::open64);
    test_open_nofollow();
    test_open_dangling_symlink();
    test_open_directory();
    test_open_exclusive();
    test_openat(libc::openat);
    #[cfg(target_os = "linux")]
    test_openat(libc::openat64);
    test_unlinkat();
    test_mkdirat();
    #[cfg(target_os = "linux")]
    test_o_tmpfile_flag();
    test_posix_mkstemp();
    test_posix_realpath_alloc();
    test_posix_realpath_noalloc();
    test_posix_realpath_errors();
    #[cfg(target_os = "linux")]
    test_posix_fadvise();
    #[cfg(not(target_os = "macos"))]
    test_posix_fallocate::<libc::off_t>(libc::posix_fallocate);
    #[cfg(target_os = "linux")]
    test_posix_fallocate::<libc::off64_t>(libc::posix_fallocate64);
    #[cfg(target_os = "linux")]
    test_fallocate::<libc::off_t>(libc::fallocate);
    #[cfg(target_os = "linux")]
    test_fallocate::<libc::off64_t>(libc::fallocate64);
    #[cfg(target_os = "linux")]
    test_sync_file_range();
    test_fsync(libc::fsync);
    #[cfg(not(target_os = "macos"))]
    test_fsync(libc::fdatasync);
    #[cfg(target_os = "linux")]
    test_copy_file_range();
    test_opendir_closedir();
    test_readdir();
    test_dirfd();
    test_fstat();
    test_fstatat();
    test_stat();
    test_lstat();
    test_futimens();
    test_utimensat();
    test_isatty();
    test_getfl();
    test_cloexec();
    #[cfg(target_os = "linux")]
    test_statx();
    #[cfg(target_os = "linux")]
    test_statx_on_empty_path();

    test_pread::<libc::off_t>(libc::pread);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    test_pread::<libc::off64_t>(libc::pread64);
    test_readv();
    test_readv_empty_bufs();
    #[cfg(not(target_os = "solaris"))]
    test_preadv();

    test_pwrite::<libc::off_t>(libc::pwrite);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    test_pwrite::<libc::off64_t>(libc::pwrite64);
    test_writev();
    test_writev_empty_bufs();
    #[cfg(not(target_os = "solaris"))]
    test_pwritev();

    test_lseek::<libc::off_t>(libc::lseek);
    #[cfg(any(target_os = "linux", target_os = "android"))]
    test_lseek::<libc::off64_t>(libc::lseek64);
    test_readlink();
    test_linkat();
    test_short_fs_operations();
}

fn test_append_seek_read_write() {
    let path = utils::prepare_with_content("miri-pass-libc-append.txt", b"abc");
    let cpath = utils::into_c_string(path);
    let fd =
        errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_RDWR | libc::O_APPEND) }).unwrap();

    unsafe {
        // Reading behaves as usual.
        assert_eq!(errno_result(libc::lseek(fd, 1, libc::SEEK_SET)).unwrap(), 1);
        assert_eq!(libc_utils::read_exact_array::<1>(fd).unwrap(), *b"b");
        assert_eq!(errno_result(libc::lseek(fd, 0, libc::SEEK_CUR)).unwrap(), 2);
        // Same for `pread`.
        let mut byte = 0u8;
        assert_eq!(errno_result(libc::pread(fd, (&mut byte as *mut u8).cast(), 1, 0)).unwrap(), 1);
        assert_eq!(byte, b'a');
        assert_eq!(errno_result(libc::lseek(fd, 0, libc::SEEK_CUR)).unwrap(), 2);

        // But writing always adds at the end.
        // The current position is 2, which would usually overwrite the `c`.
        libc_utils::write_all(fd, b"d").unwrap();
        // The current position also got updated to point at the end.
        assert_eq!(libc_utils::read_to_end(fd).unwrap(), b"");
        // Seek to beginning to check contents of the entire file.
        assert_eq!(errno_result(libc::lseek(fd, 0, libc::SEEK_SET)).unwrap(), 0);
        assert_eq!(libc_utils::read_to_end(fd).unwrap(), b"abcd");

        errno_check(libc::close(fd));

        // Also test write-only append mode.
        let fd = errno_result(libc::open(cpath.as_ptr(), libc::O_WRONLY | libc::O_APPEND)).unwrap();
        assert_eq!(errno_result(libc::lseek(fd, 1, libc::SEEK_SET)).unwrap(), 1);
        let err = errno_result(libc::read(fd, (&mut byte as *mut u8).cast(), 1)).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EBADF));
        libc_utils::write_all(fd, b"e").unwrap();
        assert_eq!(errno_result(libc::lseek(fd, 0, libc::SEEK_CUR)).unwrap(), 5);
        errno_check(libc::close(fd));

        let fd = errno_result(libc::open(cpath.as_ptr(), libc::O_RDONLY)).unwrap();
        assert_eq!(libc_utils::read_to_end(fd).unwrap(), b"abcde");
        errno_check(libc::close(fd));

        // Read-only append works but we cannot actually write.
        let fd = errno_result(libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_APPEND)).unwrap();
        let err = libc_utils::write_all(fd, b"e").unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EBADF));
        errno_check(libc::close(fd));
    }
}

#[cfg(target_os = "linux")]
#[track_caller]
fn assert_statx_matches_metadata(stx: &libc::statx, meta: &fs::Metadata, expected_size: u64) {
    use std::os::unix::fs::MetadataExt;
    let mask = stx.stx_mask;

    // Guaranteed by the shim on any Linux target.
    assert!(mask & libc::STATX_TYPE != 0);
    assert_eq!((stx.stx_mode as libc::mode_t) & libc::S_IFMT, libc::S_IFREG);
    assert!(mask & libc::STATX_MODE != 0);
    assert_ne!((stx.stx_mode as libc::mode_t) & !libc::S_IFMT, 0);
    assert!(mask & libc::STATX_SIZE != 0);
    assert_eq!(stx.stx_size, expected_size);

    // Host-dependent enrichment: only assert when the mask says the field is real.
    if mask & libc::STATX_INO != 0 {
        assert_eq!(stx.stx_ino, meta.ino());
    }
    if mask & libc::STATX_NLINK != 0 {
        assert_eq!(stx.stx_nlink as u64, meta.nlink());
    }
    if mask & libc::STATX_UID != 0 {
        assert_eq!(stx.stx_uid, meta.uid());
    }
    if mask & libc::STATX_GID != 0 {
        assert_eq!(stx.stx_gid, meta.gid());
    }
    if mask & libc::STATX_BLOCKS != 0 {
        assert_eq!(stx.stx_blocks, meta.blocks());
    }

    // Do not assert stx_blksize and stx_dev_* : there are no mask bits for them.
}

#[cfg(target_os = "linux")]
fn test_statx() {
    let bytes = b"hello";
    let path = utils::prepare_with_content("miri_test_libc_statx.txt", bytes);
    let c_path = utils::into_c_string(&path);
    let meta = fs::metadata(&path).unwrap();

    let statx_syscall = |dirfd: libc::c_int,
                         pathname: *const libc::c_char,
                         flags: libc::c_int,
                         mask: libc::c_uint,
                         statxbuf: *mut libc::statx|
     -> libc::c_int {
        unsafe {
            libc::syscall(libc::SYS_statx, dirfd, pathname, flags, mask, statxbuf)
                .try_into()
                .unwrap()
        }
    };

    // Relative to working directory.
    unsafe {
        let old_cwd = env::current_dir().unwrap();
        env::set_current_dir(path.parent().unwrap()).unwrap();

        let mut stx = MaybeUninit::<libc::statx>::zeroed();
        errno_check(libc::statx(
            libc::AT_FDCWD,
            c"miri_test_libc_statx.txt".as_ptr(),
            0,
            libc::STATX_BASIC_STATS | libc::STATX_BTIME,
            stx.as_mut_ptr(),
        ));

        let stx = stx.assume_init();
        assert_statx_matches_metadata(&stx, &meta, bytes.len() as u64);

        env::set_current_dir(old_cwd).unwrap();
    }

    // Setting AT_EMPTY_PATH is fine even if the path is not actually empty.
    unsafe {
        let mut stx = MaybeUninit::<libc::statx>::zeroed();
        errno_check(statx_syscall(
            libc::AT_FDCWD,
            c_path.as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_BASIC_STATS | libc::STATX_BTIME,
            stx.as_mut_ptr(),
        ));

        let stx = stx.assume_init();
        assert_statx_matches_metadata(&stx, &meta, bytes.len() as u64);
    }

    // dirfd is ignored because our path is absolute.
    assert!(path.is_absolute());
    unsafe {
        let mut stx = MaybeUninit::<libc::statx>::zeroed();
        errno_check(libc::statx(
            999, // dirfd
            c_path.as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_BASIC_STATS | libc::STATX_BTIME,
            stx.as_mut_ptr(),
        ));

        let stx = stx.assume_init();
        assert_statx_matches_metadata(&stx, &meta, bytes.len() as u64);
    }

    // Test some error conditions.
    unsafe {
        let mut stx = MaybeUninit::<libc::statx>::zeroed();
        errno_check_err!(
            libc::statx(
                libc::AT_FDCWD,
                c"doesnotexist".as_ptr(),
                0,
                libc::STATX_BASIC_STATS,
                stx.as_mut_ptr(),
            ),
            libc::ENOENT
        );
        errno_check_err!(
            statx_syscall(
                999, // bad dirfd
                c"doesnotexist".as_ptr(),
                0,
                libc::STATX_BASIC_STATS,
                stx.as_mut_ptr(),
            ),
            libc::EBADF
        );
        errno_check_err!(
            libc::statx(
                libc::AT_FDCWD,
                ptr::null(), // null path
                0,
                libc::STATX_BASIC_STATS,
                stx.as_mut_ptr(),
            ),
            libc::EFAULT
        );
    }

    // Symlink following.
    if utils::have_symlink_permission() {
        let symlinkpath = utils::prepare("miri_test_libc_statx.link");
        let c_symlinkpath = utils::into_c_string(&symlinkpath);
        fs::symlink(&path, &symlinkpath).unwrap();
        unsafe {
            let mut stx = MaybeUninit::<libc::statx>::zeroed();
            errno_check(libc::statx(
                999, // dirfd
                c_symlinkpath.as_ptr(),
                libc::AT_EMPTY_PATH,
                libc::STATX_BASIC_STATS | libc::STATX_BTIME,
                stx.as_mut_ptr(),
            ));
            let stx = stx.assume_init();
            assert_statx_matches_metadata(&stx, &meta, bytes.len() as u64);
        }
        unsafe {
            let mut stx = MaybeUninit::<libc::statx>::zeroed();
            errno_check(libc::statx(
                999, // dirfd
                c_symlinkpath.as_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
                libc::STATX_BASIC_STATS,
                stx.as_mut_ptr(),
            ));
            let stx = stx.assume_init();
            assert!(stx.stx_mask & libc::STATX_TYPE != 0);
            assert_eq!((stx.stx_mode as libc::mode_t) & libc::S_IFMT, libc::S_IFLNK);
            assert!(stx.stx_mask & libc::STATX_MODE != 0);
            assert_ne!((stx.stx_mode as libc::mode_t) & !libc::S_IFMT, 0);
        }
        fs::remove_file(&symlinkpath).unwrap();
    }

    // Relative to a dirfd.
    let dirfd = errno_result(unsafe {
        libc::open(
            utils::into_c_string(path.parent().unwrap()).as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY,
        )
    })
    .unwrap();
    unsafe {
        let mut stx = MaybeUninit::<libc::statx>::zeroed();
        errno_check(statx_syscall(
            dirfd,
            c"miri_test_libc_statx.txt".as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_BASIC_STATS,
            stx.as_mut_ptr(),
        ));

        let stx = stx.assume_init();
        assert_statx_matches_metadata(&stx, &meta, bytes.len() as u64);
    }
    errno_check(unsafe { libc::close(dirfd) });

    fs::remove_file(&path).unwrap();
}

#[cfg(target_os = "linux")]
fn test_statx_on_empty_path() {
    let bytes = b"hello";
    let path = utils::prepare_with_content("miri_test_libc_statx_fd.txt", bytes);
    let file = File::open(&path).unwrap();
    let meta = file.metadata().unwrap();

    unsafe {
        let mut stx = MaybeUninit::<libc::statx>::zeroed();
        errno_check(libc::statx(
            file.as_raw_fd(),
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_BASIC_STATS | libc::STATX_BTIME,
            stx.as_mut_ptr(),
        ));

        let stx = stx.assume_init();
        assert_statx_matches_metadata(&stx, &meta, bytes.len() as u64);
    }

    // If we don't set AT_EMPTY_PATH, we get an error.
    unsafe {
        let mut stx = MaybeUninit::<libc::statx>::zeroed();
        let err = errno_result(libc::statx(
            file.as_raw_fd(),
            c"".as_ptr(),
            0,
            libc::STATX_BASIC_STATS | libc::STATX_BTIME,
            stx.as_mut_ptr(),
        ))
        .unwrap_err();
        assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT);
    }

    drop(file);
    fs::remove_file(&path).unwrap();

    // Test it on a pipe as well.
    unsafe {
        let mut fds = [0; 2];
        errno_check(libc::pipe(fds.as_mut_ptr()));

        let mut statx_buf = MaybeUninit::<libc::statx>::zeroed();

        errno_check(libc::statx(
            fds[0],
            c"".as_ptr(),
            libc::AT_EMPTY_PATH,
            libc::STATX_BASIC_STATS,
            statx_buf.as_mut_ptr(),
        ));

        let statx_buf = statx_buf.assume_init();

        assert_ne!(statx_buf.stx_mask & libc::STATX_TYPE, 0);
        assert_eq!((statx_buf.stx_mode as libc::mode_t) & libc::S_IFMT, libc::S_IFIFO);
        assert_ne!(statx_buf.stx_mask & libc::STATX_MODE, 0);
        assert_ne!((statx_buf.stx_mode as libc::mode_t) & !libc::S_IFMT, 0);
        assert_ne!(statx_buf.stx_mask & libc::STATX_SIZE, 0);
        assert_eq!(statx_buf.stx_size, 0);

        if cfg!(miri) {
            // Synthetic metadata must not advertise host-only fields.
            assert_eq!(statx_buf.stx_mask & libc::STATX_INO, 0);
            assert_eq!(statx_buf.stx_mask & libc::STATX_NLINK, 0);
            assert_eq!(statx_buf.stx_mask & libc::STATX_UID, 0);
            assert_eq!(statx_buf.stx_mask & libc::STATX_GID, 0);
            assert_eq!(statx_buf.stx_mask & libc::STATX_BLOCKS, 0);
        }

        errno_check(libc::close(fds[0]));
        errno_check(libc::close(fds[1]));
    }
}

fn test_open_args(
    open: unsafe extern "C" fn(path: *const libc::c_char, oflag: libc::c_int, ...) -> libc::c_int,
) {
    let path = utils::prepare_with_content("miri_test_open_args.txt", &[]);
    let name = utils::into_c_string(path);

    // Works with 2 or 3 arguments.
    let _fd = errno_result(unsafe { open(name.as_ptr(), libc::O_RDONLY) }).unwrap();
    let _fd = errno_result(unsafe { open(name.as_ptr(), libc::O_RDONLY, 42) }).unwrap();
}

fn test_open_nofollow() {
    // Regular files work like normal.
    let bytes = b"Hello, World!\n";
    let path = utils::prepare_with_content("miri_test_nofollow_not_symlink.txt", bytes);
    let cpath = utils::into_c_string(path);
    let fd =
        errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_NOFOLLOW | libc::O_CLOEXEC) })
            .unwrap();
    let data = libc_utils::read_to_end(fd).unwrap();
    assert_eq!(*bytes, *data);
    errno_check(unsafe { libc::close(fd) });

    // But trying to open a symlink errors.
    if utils::have_symlink_permission() {
        let path = utils::prepare_with_content("miri_test_open_nofollow_symlink_target.txt", bytes);
        let symlink_path = utils::prepare("miri_test_open_nofollow_symlink.txt");
        fs::symlink(&path, &symlink_path).unwrap();
        let symlink_cpath = utils::into_c_string(symlink_path);
        let err = errno_result(unsafe {
            libc::open(symlink_cpath.as_ptr(), libc::O_NOFOLLOW | libc::O_CLOEXEC)
        })
        .unwrap_err();
        // FreeBSD returns EMLINK when encountering a symlink on the final path segment with O_NOFOLLOW
        // while POSIX specifies returning ELOOP. Since this test is run on both native FreeBSD and native
        // Linux hosts, we just assert that its either of those error codes.
        assert!(
            matches!(err.raw_os_error().unwrap(), libc::ELOOP | libc::EMLINK),
            "unexpected errno: {err}"
        );

        // Also check symlink to directory.
        let symlink_path = utils::prepare("miri_test_open_nofollow_symlink_to_dir");
        // We make the symlink point to its parent directory.
        fs::symlink(&symlink_path.parent().unwrap(), &symlink_path).unwrap();
        let symlink_cpath = utils::into_c_string(symlink_path);
        let err = errno_result(unsafe { libc::open(symlink_cpath.as_ptr(), libc::O_NOFOLLOW) })
            .unwrap_err();
        assert!(
            matches!(err.raw_os_error().unwrap(), libc::ELOOP | libc::EMLINK),
            "unexpected errno: {err}"
        );
        // If we set O_DIRECTORY, we get ENOTDIR on Linux, but still EMLINK on FreeBSD.
        // On Windows hosts we get FilesystemLoop which translates to ELOOP.
        let err = errno_result(unsafe {
            libc::open(symlink_cpath.as_ptr(), libc::O_NOFOLLOW | libc::O_DIRECTORY)
        })
        .unwrap_err();
        assert!(
            matches!(err.raw_os_error().unwrap(), libc::ENOTDIR | libc::ELOOP | libc::EMLINK),
            "unexpected errno: {err}"
        );
    }
}

fn test_open_dangling_symlink() {
    if !utils::have_symlink_permission() {
        return;
    }

    let symlink_path = utils::prepare("miri_test_open_dangling_symlink");
    fs::symlink("does-not-exist", &symlink_path).unwrap();
    let symlink_cpath = utils::into_c_string(symlink_path);

    let err =
        errno_result(unsafe { libc::open(symlink_cpath.as_ptr(), libc::O_RDONLY) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT, "unexpected errno: {err}");
    let err =
        errno_result(unsafe { libc::open(symlink_cpath.as_ptr(), libc::O_NOFOLLOW) }).unwrap_err();
    assert!(
        matches!(err.raw_os_error().unwrap(), libc::ELOOP | libc::EMLINK),
        "unexpected errno: {err}"
    );
    let err =
        errno_result(unsafe { libc::open(symlink_cpath.as_ptr(), libc::O_DIRECTORY) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT, "unexpected errno: {err}");
}

fn test_open_directory() {
    let dir_path = utils::prepare("miri_test_open_directory");
    fs::create_dir(&dir_path).unwrap();
    let dir_name = utils::into_c_string(dir_path);

    // Opening it for read-write fails.
    let err = errno_result(unsafe { libc::open(dir_name.as_ptr(), libc::O_RDWR) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EISDIR);

    // Opening it for reading succeeds, but then reading/writing fails.
    let fd = errno_result(unsafe { libc::open(dir_name.as_ptr(), libc::O_RDONLY) }).unwrap();
    let mut buf = [0u8; 4];
    let err =
        errno_result(unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EISDIR, "unexpected errno: {err}");
    let err = errno_result(unsafe { libc::write(fd, buf.as_ptr().cast(), buf.len()) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EBADF, "unexpected errno: {err}");
    errno_check(unsafe { libc::close(fd) });

    // Ensure it errors on non-directories when we add the flag.
    let path = utils::prepare_with_content("miri_test_fs_not_a_dir.txt", &[]);
    let err = errno_result(unsafe {
        libc::open(utils::into_c_string(path).as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY)
    })
    .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOTDIR);
    // Error on non-existing name.
    let err = errno_result(unsafe {
        libc::open(c"doesnotexist".as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY)
    })
    .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT);
    // Error with O_CREAT. Error code differs on FreeBSD.
    let err = errno_result(unsafe {
        libc::open(c"doesnotexist".as_ptr(), libc::O_CREAT | libc::O_DIRECTORY, 0o666)
    })
    .unwrap_err();
    assert!(matches!(err.raw_os_error().unwrap(), libc::EINVAL | libc::ENOENT));

    if utils::have_symlink_permission() {
        // Also check symlink behavior.
        let symlink_path = utils::prepare("miri_test_open_directory_symlink");
        // We make the symlink point to its parent directory.
        fs::symlink(&symlink_path.parent().unwrap(), &symlink_path).unwrap();
        let symlink_cpath = utils::into_c_string(symlink_path);
        let fd =
            errno_result(unsafe { libc::open(symlink_cpath.as_ptr(), libc::O_DIRECTORY) }).unwrap();
        errno_check(unsafe { libc::close(fd) });
    }
}

fn test_open_exclusive() {
    let path = utils::prepare("miri_test_open_exclusive.txt");
    let cpath = utils::into_c_string(path);

    let fd = errno_result(unsafe {
        libc::open(cpath.as_ptr(), libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL, 0o666)
    })
    .unwrap();
    errno_check(unsafe { libc::close(fd) });

    let exist_err = errno_result(unsafe {
        libc::open(cpath.as_ptr(), libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL, 0o666)
    })
    .unwrap_err();
    assert_eq!(exist_err.raw_os_error().unwrap(), libc::EEXIST, "unexpected errno: {exist_err}");
}

fn test_openat(
    openat: unsafe extern "C" fn(
        dirfd: libc::c_int,
        pathname: *const libc::c_char,
        flags: libc::c_int,
        ...
    ) -> libc::c_int,
) {
    let path = utils::prepare("miri_test_openat");
    fs::create_dir(&path).unwrap();
    fs::create_dir(&path.join("dir")).unwrap();
    fs::write(path.join("file.txt"), b"data").unwrap();
    let cpath = utils::into_c_string(&path);

    // Absolute path, can use garbage dirfd.
    let dirfd = errno_result(unsafe { openat(999, cpath.as_ptr(), libc::O_DIRECTORY) }).unwrap();

    // Open file relative to dirfd.
    let fd = errno_result(unsafe { openat(dirfd, c"file.txt".as_ptr(), libc::O_RDWR) }).unwrap();
    let data = libc_utils::read_to_end(fd).unwrap();
    assert_eq!(&data, b"data");
    errno_check(unsafe { libc::close(fd) });
    // That should error with O_DIRECTORY.
    let err = errno_result(unsafe { openat(dirfd, c"file.txt".as_ptr(), libc::O_DIRECTORY) })
        .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOTDIR);

    // Open dir relative to handle.
    let dirfd2 =
        errno_result(unsafe { openat(dirfd, c"dir".as_ptr(), libc::O_DIRECTORY) }).unwrap();
    errno_check(unsafe { libc::close(dirfd2) });

    // Re-open dir relative to itself. Even without O_DIRECTORY.
    let dirfd2 = errno_result(unsafe { openat(dirfd, c".".as_ptr(), libc::O_RDONLY) }).unwrap();
    let fd = errno_result(unsafe { openat(dirfd2, c"file.txt".as_ptr(), libc::O_RDWR) }).unwrap();
    errno_check(unsafe { libc::close(fd) });
    errno_check(unsafe { libc::close(dirfd2) });

    // Empty path errors.
    let err = errno_result(unsafe { openat(dirfd, c"".as_ptr(), libc::O_RDONLY) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT);

    // Open things via symlink.
    if utils::have_symlink_permission() {
        fs::symlink("dir", path.join("dirlink")).unwrap();
        fs::symlink("../file.txt", path.join("dir/filelink")).unwrap();
        let dirfd2 =
            errno_result(unsafe { openat(dirfd, c"dirlink".as_ptr(), libc::O_RDONLY) }).unwrap();
        // This link points to above `dirfd2` but that should still work.
        let fd =
            errno_result(unsafe { openat(dirfd2, c"filelink".as_ptr(), libc::O_RDONLY) }).unwrap();
        let data = libc_utils::read_to_end(fd).unwrap();
        assert_eq!(&data, b"data");
        errno_check(unsafe { libc::close(fd) });
        errno_check(unsafe { libc::close(dirfd2) });

        // FIXME: O_NOFOLLOW does not work with openat on Windows hosts.
        // See <https://github.com/rust-lang/miri/issues/5406>.
        // cfg(bootstrap) -- remove `if` on bootstrap bump so test always runs
        if cfg!(not(windows_host)) {
            // That should fail with O_NOFOLLOW.
            let err = errno_result(unsafe { openat(dirfd, c"dirlink".as_ptr(), libc::O_NOFOLLOW) })
                .unwrap_err();
            assert!(
                matches!(err.raw_os_error().unwrap(), libc::ELOOP | libc::EMLINK),
                "unexpected errno: {err}"
            );
            let err =
                errno_result(unsafe { openat(dirfd, c"dir/filelink".as_ptr(), libc::O_NOFOLLOW) })
                    .unwrap_err();
            assert!(
                matches!(err.raw_os_error().unwrap(), libc::ELOOP | libc::EMLINK),
                "unexpected errno: {err}"
            );
            // But if only the first component is a symlink, that works fine.
            fs::rename(path.join("file.txt"), path.join("dir/file.txt")).unwrap();
            let fd = errno_result(unsafe {
                openat(dirfd, c"dirlink/file.txt".as_ptr(), libc::O_NOFOLLOW)
            })
            .unwrap();
            let data = libc_utils::read_to_end(fd).unwrap();
            assert_eq!(&data, b"data");
            errno_check(unsafe { libc::close(fd) });
        }
    }

    errno_check(unsafe { libc::close(dirfd) });
}

fn test_unlinkat() {
    let path = utils::prepare("miri_test_unlinkat");
    fs::create_dir(&path).unwrap();
    let cpath = utils::into_c_string(&path);
    let dirfd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_DIRECTORY) }).unwrap();

    let unlinkat = |dirfd: libc::c_int, path: &CStr, flags: libc::c_int| {
        errno_result0(unsafe { libc::unlinkat(dirfd, path.as_ptr(), flags) })
    };

    // Remove a file relative to dirfd.
    fs::write(path.join("file.txt"), b"data").unwrap();
    unlinkat(dirfd, c"file.txt", 0).unwrap();
    assert!(!path.join("file.txt").exists());
    // Now it is gone, so removing it again fails.
    assert_os_err!(unlinkat(dirfd, c"file.txt", 0).unwrap_err(), libc::ENOENT);

    // Remove a file via its absolute path, can use garbage dirfd.
    fs::write(path.join("file.txt"), b"data").unwrap();
    let cfile = utils::into_c_string(path.join("file.txt"));
    unlinkat(999, &cfile, 0).unwrap();
    assert!(!path.join("file.txt").exists());

    // With `AT_FDCWD`, a relative path is relative to the working directory, not to an FD.
    let original_cwd = env::current_dir().unwrap();
    env::set_current_dir(&path).unwrap();
    let cwd_file = Path::new("miri_test_unlinkat_cwd");
    fs::write(cwd_file, b"data").unwrap();
    unlinkat(libc::AT_FDCWD, c"miri_test_unlinkat_cwd", 0).unwrap();
    assert!(!cwd_file.exists());
    env::set_current_dir(original_cwd).unwrap();

    // Remove a directory, which has to be empty.
    fs::create_dir(path.join("dir")).unwrap();
    fs::write(path.join("dir/file.txt"), b"data").unwrap();
    // Test error when it is not empty.
    // POSIX allows either of these errors.
    assert_os_err!(
        unlinkat(dirfd, c"dir", libc::AT_REMOVEDIR).unwrap_err(),
        libc::ENOTEMPTY | libc::EEXIST
    );
    unlinkat(dirfd, c"dir/file.txt", 0).unwrap();
    unlinkat(dirfd, c"dir", libc::AT_REMOVEDIR).unwrap();
    assert!(!path.join("dir").exists());

    // Symlinks are removed themselves, their targets are left alone.
    if utils::have_symlink_permission() {
        fs::write(path.join("file.txt"), b"data").unwrap();
        fs::create_dir(path.join("dir")).unwrap();
        // Check both paths relative to dirfd, and absolute paths.
        for (fd, base) in [(dirfd, PathBuf::new()), (999, path.clone())] {
            fs::symlink("file.txt", path.join("filelink")).unwrap();
            fs::symlink("dir", path.join("dirlink")).unwrap();
            let filelink = utils::into_c_string(base.join("filelink"));
            let dirlink = utils::into_c_string(base.join("dirlink"));

            unlinkat(fd, &filelink, 0).unwrap();
            assert!(path.join("filelink").symlink_metadata().is_err());
            assert!(path.join("file.txt").exists());

            // A symlink to a directory is not a directory, so `AT_REMOVEDIR` fails.
            assert_os_err!(unlinkat(fd, &dirlink, libc::AT_REMOVEDIR).unwrap_err(), libc::ENOTDIR);
            // But it can be removed like a file.
            unlinkat(fd, &dirlink, 0).unwrap();
            assert!(path.join("dirlink").symlink_metadata().is_err());
            assert!(path.join("dir").exists());
        }
        unlinkat(dirfd, c"dir", libc::AT_REMOVEDIR).unwrap();
    }

    // A relative path needs a dirfd that is an open directory.
    assert_os_err!(unlinkat(999, c"file.txt", 0).unwrap_err(), libc::EBADF);
    let file = File::create(path.join("file.txt")).unwrap();
    assert_os_err!(unlinkat(file.as_raw_fd(), c"file.txt", 0).unwrap_err(), libc::ENOTDIR);
    unlinkat(dirfd, c"file.txt", 0).unwrap();

    errno_check(unsafe { libc::close(dirfd) });
}

fn test_mkdirat() {
    let path = utils::prepare("miri_test_mkdirat");
    fs::create_dir(&path).unwrap();
    let cpath = utils::into_c_string(&path);
    let dirfd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_DIRECTORY) }).unwrap();

    let mkdirat = |dirfd: libc::c_int, path: &CStr, mode: libc::mode_t| {
        errno_result0(unsafe { libc::mkdirat(dirfd, path.as_ptr(), mode) })
    };

    // Make a dir relative to dirfd.
    mkdirat(dirfd, c"subdir", 0o777).unwrap();
    assert!(path.join("subdir").is_dir());
    // It already exists; creating it again will fail.
    assert_os_err!(mkdirat(dirfd, c"subdir", 0o777).unwrap_err(), libc::EEXIST);

    // Make a dir via its absolute path, can use garbage dirfd.
    let cdir = utils::into_c_string(path.join("abs_subdir"));
    mkdirat(999, &cdir, 0o777).unwrap();
    assert!(path.join("abs_subdir").is_dir());

    // With `AT_FDCWD`, a relative path is relative to the working directory, not to an FD.
    let original_cwd = env::current_dir().unwrap();
    env::set_current_dir(&path).unwrap();
    mkdirat(libc::AT_FDCWD, c"miri_test_mkdirat_cwd", 0o777).unwrap();
    assert!(path.join("miri_test_mkdirat_cwd").is_dir());
    env::set_current_dir(original_cwd).unwrap();

    // A relative path needs a dirfd that is an open directory.
    assert_os_err!(mkdirat(999, c"rel_subdir", 0o777).unwrap_err(), libc::EBADF);
    let file = File::create(path.join("file.txt")).unwrap();
    assert_os_err!(mkdirat(file.as_raw_fd(), c"rel_subdir", 0o777).unwrap_err(), libc::ENOTDIR);

    errno_check(unsafe { libc::close(dirfd) });
}

fn test_create_read_write() {
    let content = b"hello test";
    let path = utils::prepare("miri_test_create_read_write.txt");
    let cpath = utils::into_c_string(&path);

    let fd =
        errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_WRONLY | libc::O_CREAT, 0o666) })
            .unwrap();
    let read_err = libc_utils::read_to_end(fd).unwrap_err(); // cannot read from WRONLY
    assert_eq!(read_err.raw_os_error().unwrap(), libc::EBADF, "unexpected errno: {read_err}");
    libc_utils::write_all(fd, content).unwrap();
    errno_check(unsafe { libc::close(fd) });

    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) }).unwrap();
    let write_err = libc_utils::write_all(fd, content).unwrap_err();
    assert_eq!(write_err.raw_os_error().unwrap(), libc::EBADF, "unexpected errno: {write_err}");
    let data = libc_utils::read_to_end(fd).unwrap();
    assert_eq!(*content, *data);
    errno_check(unsafe { libc::close(fd) });

    // We can also create with RDONLY.
    fs::remove_file(&path).unwrap();
    let fd =
        errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CREAT, 0o666) })
            .unwrap();
    let write_err = libc_utils::write_all(fd, content).unwrap_err();
    assert_eq!(write_err.raw_os_error().unwrap(), libc::EBADF, "unexpected errno: {write_err}");
    let data = libc_utils::read_to_end(fd).unwrap();
    assert!(data.is_empty());
    errno_check(unsafe { libc::close(fd) });
}

fn test_dup_stdout_stderr() {
    unsafe {
        let new_stdout = errno_result(libc::fcntl(1, libc::F_DUPFD, 0)).unwrap();
        let new_stderr = errno_result(libc::fcntl(2, libc::F_DUPFD, 0)).unwrap();
        libc_utils::write_all(new_stdout, b"hello stdout\n").unwrap();
        libc_utils::write_all(new_stderr, b"hello stderr\n").unwrap();
        errno_check(libc::close(new_stdout));
        errno_check(libc::close(new_stderr));
    }
}

/// This test assumes that there are no gaps in the FD table and the next free slot is less than 50.
fn test_dup() {
    let bytes = b"dup and dup2";
    let path = utils::prepare_with_content("miri_test_libc_dup.txt", bytes);
    let name = utils::into_c_string(path);

    unsafe {
        let fd = errno_result(libc::open(name.as_ptr(), libc::O_RDONLY)).unwrap();
        assert!(fd < 50);
        let new_fd = errno_result(libc::dup(fd)).unwrap();
        assert_eq!(new_fd, fd + 1);
        let new_fd = errno_result(libc::dup2(fd, new_fd)).unwrap(); // overwrite the one we just dup'd
        assert_eq!(new_fd, fd + 1);
        let new_fd2 = errno_result(libc::dup2(fd, 99)).unwrap();
        assert_eq!(new_fd2, 99);
        let new_fd3 = errno_result(libc::fcntl(new_fd2, libc::F_DUPFD, 999)).unwrap();
        assert_eq!(new_fd3, 999);
        errno_check(libc::close(new_fd2));

        let mut first_buf = [0u8; 4];
        let first_len = libc::read(fd, first_buf.as_mut_ptr() as *mut libc::c_void, 4);
        assert!(first_len > 0);
        let first_len = first_len as usize;
        assert_eq!(first_buf[..first_len], bytes[..first_len]);
        let remaining_bytes = &bytes[first_len..];

        let mut second_buf = [0u8; 4];
        let second_len = libc::read(new_fd, second_buf.as_mut_ptr() as *mut libc::c_void, 4);
        assert!(second_len > 0);
        let second_len = second_len as usize;
        assert_eq!(second_buf[..second_len], remaining_bytes[..second_len]);
        let remaining_bytes = &remaining_bytes[second_len..];

        let mut third_buf = [0u8; 4];
        let third_len = libc::read(new_fd3, third_buf.as_mut_ptr() as *mut libc::c_void, 4);
        assert!(third_len > 0);
        let third_len = third_len as usize;
        assert_eq!(third_buf[..third_len], remaining_bytes[..third_len]);

        // dup'ing to invalid FD numbers should fail.
        let err = errno_result(libc::dup2(1, -1)).unwrap_err();
        assert_eq!(err.raw_os_error().unwrap(), libc::EBADF);
        let err = errno_result(libc::dup2(1, i32::MAX)).unwrap_err();
        assert_eq!(err.raw_os_error().unwrap(), libc::EBADF);
        let err = errno_result(libc::fcntl(1, libc::F_DUPFD, -1)).unwrap_err();
        assert_eq!(err.raw_os_error().unwrap(), libc::EINVAL);
        let err = errno_result(libc::fcntl(1, libc::F_DUPFD, i32::MAX)).unwrap_err();
        assert_eq!(err.raw_os_error().unwrap(), libc::EINVAL);

        // Cleanup
        let err = errno_result(libc::close(99)).unwrap_err(); // new_fd2, already closed above!
        assert_eq!(err.raw_os_error().unwrap(), libc::EBADF);
        errno_check(libc::close(999)); // new_fd3
    }
}

fn test_fcntl_getfd() {
    // This should succeed for FDs that exist and fail for those that do not.
    assert_eq!(errno_result(unsafe { libc::fcntl(0, libc::F_GETFD) }).unwrap(), 0);
    errno_check_err!(unsafe { libc::fcntl(1337, libc::F_GETFD) }, libc::EBADF);

    // It should also reflect whether CLOEXEC was set.
    let path = utils::prepare_with_content("miri-test-getfd.txt", &[]);
    let cpath = utils::into_c_string(&path);
    for (open_flag, fd_flag) in [(0, 0), (libc::O_CLOEXEC, libc::FD_CLOEXEC)] {
        let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), open_flag) }).unwrap();
        assert_eq!(errno_result(unsafe { libc::fcntl(fd, libc::F_GETFD) }).unwrap(), fd_flag);
    }
}

fn test_canonicalize_too_long() {
    // Make sure we get an error for long paths.
    let too_long = "x/".repeat(libc::PATH_MAX.try_into().unwrap());
    assert!(fs::canonicalize(too_long).is_err());
}

fn test_rename() {
    let path1 = utils::prepare_with_content("miri_test_libc_fs_source.txt", b"");
    let path2 = utils::prepare("miri_test_libc_fs_rename_destination.txt");

    let c_path1 = utils::into_c_string(&path1);
    let c_path2 = utils::into_c_string(&path2);

    // Renaming should succeed
    errno_check(unsafe { libc::rename(c_path1.as_ptr(), c_path2.as_ptr()) });
    // Check that old file path isn't present
    assert_os_err!(path1.metadata().unwrap_err(), libc::ENOENT);
    // Check that the file has moved successfully
    assert!(path2.metadata().unwrap().is_file());

    // Renaming a nonexistent file should fail
    errno_check_err!(unsafe { libc::rename(c_path1.as_ptr(), c_path2.as_ptr()) }, libc::ENOENT);
    // Verify null ptr behavior.
    errno_check_err!(unsafe { libc::rename(ptr::null(), c_path2.as_ptr()) }, libc::EFAULT);
    errno_check_err!(unsafe { libc::rename(c_path2.as_ptr(), ptr::null()) }, libc::EFAULT);

    fs::remove_file(&path2).unwrap();
}

fn test_renameat() {
    let temp = utils::prepare("miri_test_renameat");
    fs::create_dir(&temp).unwrap();
    let source = temp.join("source");
    let dest = temp.join("dest");
    fs::create_dir(&source).unwrap();
    fs::create_dir(&dest).unwrap();
    fs::write(source.join("file"), b"source").unwrap();
    fs::write(dest.join("file"), b"destination").unwrap();

    let open_dir = |path: &Path| {
        let path = utils::into_c_string(path);
        errno_result(unsafe { libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY) })
            .unwrap()
    };
    let source_fd = open_dir(&source);
    let dest_fd = open_dir(&dest);
    let file = File::open(source.join("file")).unwrap();

    let renameat = |oldfd, old: &CStr, newfd, new: &CStr| unsafe {
        errno_result0(libc::renameat(oldfd, old.as_ptr(), newfd, new.as_ptr()))
    };

    // A relative path requires a valid fd on either side.
    assert_os_err!(renameat(-1, c"file", dest_fd, c"file").unwrap_err(), libc::EBADF);
    assert_os_err!(renameat(source_fd, c"file", -1, c"file").unwrap_err(), libc::EBADF);

    // A regular file fd cannot serve as the base for a relative path.
    assert_os_err!(
        renameat(file.as_raw_fd(), c"file", dest_fd, c"file").unwrap_err(),
        libc::ENOTDIR
    );
    assert_os_err!(
        renameat(source_fd, c"file", file.as_raw_fd(), c"file").unwrap_err(),
        libc::ENOTDIR
    );

    // An empty source path is invalid even with a valid directory fd.
    assert_os_err!(renameat(source_fd, c"", dest_fd, c"file").unwrap_err(), libc::ENOENT);
    drop(file);

    // A regular file cannot replace a directory. Both paths stay intact.
    let dest_dir = dest.join("directory");
    fs::create_dir(&dest_dir).unwrap();
    // On Windows hosts, Miri reports this as EPERM.
    assert_os_err!(
        renameat(source_fd, c"file", dest_fd, c"directory").unwrap_err(),
        libc::EISDIR | libc::EPERM
    );
    assert!(dest_dir.is_dir());
    assert_eq!(fs::read(source.join("file")).unwrap(), b"source");
    fs::remove_dir(dest_dir).unwrap();

    // After moving the source directory, use its original fd to rename the file
    // over an existing destination file.
    let moved = temp.join("moved");
    fs::rename(&source, &moved).unwrap();
    renameat(source_fd, c"file", dest_fd, c"file").unwrap();
    assert!(!moved.join("file").exists());
    assert_eq!(fs::read(dest.join("file")).unwrap(), b"source");

    // Absolute paths ignore the supplied fds, even when they are invalid.
    let oldpath = utils::into_c_string(dest.join("file"));
    let newpath = utils::into_c_string(moved.join("file"));
    renameat(-1, &oldpath, -1, &newpath).unwrap();
    assert_eq!(fs::read(moved.join("file")).unwrap(), b"source");

    // AT_FDCWD resolves paths relative to the current directory.
    let cwd = env::current_dir().unwrap();
    env::set_current_dir(&temp).unwrap();
    renameat(libc::AT_FDCWD, c"moved/file", libc::AT_FDCWD, c"dest/file").unwrap();
    env::set_current_dir(cwd).unwrap();
    assert_eq!(fs::read(dest.join("file")).unwrap(), b"source");

    errno_check(unsafe { libc::close(source_fd) });
    errno_check(unsafe { libc::close(dest_fd) });
    fs::remove_file(dest.join("file")).unwrap();
    fs::remove_dir(moved).unwrap();
    fs::remove_dir(dest).unwrap();
    fs::remove_dir(temp).unwrap();
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn test_renameat2() {
    let source = utils::prepare("miri_test_renameat2_source");
    let dest = utils::prepare("miri_test_renameat2_dest");
    let cwd = env::current_dir().unwrap();
    env::set_current_dir(source.parent().unwrap()).unwrap();
    let old = utils::into_c_string(source.file_name().unwrap());
    let new = utils::into_c_string(&dest);

    // AT_FDCWD resolves the relative source, and the absolute
    // destination ignores its directory fd, so -1 is valid here.
    let rename_with_flags =
        |flags| unsafe { libc::renameat2(libc::AT_FDCWD, old.as_ptr(), -1, new.as_ptr(), flags) };
    fs::write(&source, b"source").unwrap();

    // With two absolute paths, both directory fds are ignored.
    assert!(source.is_absolute() && dest.is_absolute());
    let absolute_old = utils::into_c_string(&source);
    errno_check(unsafe {
        libc::renameat2(
            -1,
            absolute_old.as_ptr(),
            -1,
            new.as_ptr(),
            // Android defines RENAME_NOREPLACE as a signed integer.
            libc::RENAME_NOREPLACE as libc::c_uint,
        )
    });
    assert!(!source.exists());
    assert_eq!(fs::read(&dest).unwrap(), b"source");

    // Try renaming with the noreplace flag, which should fail if the destination exists.
    fs::write(&source, b"second").unwrap();
    errno_check_err!(rename_with_flags(libc::RENAME_NOREPLACE as libc::c_uint), libc::EEXIST);
    assert_eq!(fs::read(&source).unwrap(), b"second");
    assert_eq!(fs::read(&dest).unwrap(), b"source");

    errno_check(rename_with_flags(0));
    assert!(!source.try_exists().unwrap());
    assert_eq!(fs::read(&dest).unwrap(), b"second");
    fs::remove_file(&dest).unwrap();
    env::set_current_dir(cwd).unwrap();
}

fn test_mkdir() {
    let path = utils::prepare("miri_test_libc_mkdir");
    let cpath = utils::into_c_string(&path);

    // Creating a directory should succeed.
    errno_check(unsafe { libc::mkdir(cpath.as_ptr(), 0o777) });
    assert!(path.metadata().unwrap().is_dir());

    // Creating the same directory again should fail since it already exists.
    let err = errno_result(unsafe { libc::mkdir(cpath.as_ptr(), 0o777) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EEXIST);

    // Creating a directory whose parent does not exist should fail.
    let missing_parent = utils::into_c_string(path.join("nonexistent").join("child"));
    let err = errno_result(unsafe { libc::mkdir(missing_parent.as_ptr(), 0o777) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT);

    // Creating a directory below a path that is actually a file should fail.
    let file_path = utils::prepare_with_content("miri_test_libc_mkdir_file.txt", b"hello");
    let bad_child = utils::into_c_string(file_path.join("child"));
    let err = errno_result(unsafe { libc::mkdir(bad_child.as_ptr(), 0o777) }).unwrap_err();

    if cfg!(miri) {
        // Miri error here is host-dependent (Windows returns ENOENT, the rest return ENOTDIR)
        assert!(matches!(err.raw_os_error().unwrap(), libc::ENOENT | libc::ENOTDIR));
    } else {
        assert_eq!(err.raw_os_error().unwrap(), libc::ENOTDIR);
    }

    fs::remove_file(&file_path).unwrap();
    fs::remove_dir(&path).unwrap();
}

fn test_rmdir() {
    let path = utils::prepare("miri_test_libc_rmdir");
    fs::create_dir(&path).unwrap();
    let cpath = utils::into_c_string(&path);

    // Removing a non-empty directory should fail.
    let child = path.join("child");
    fs::create_dir(&child).unwrap();
    let err = errno_result(unsafe { libc::rmdir(cpath.as_ptr()) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOTEMPTY);
    fs::remove_dir(&child).unwrap();

    // Removing an empty directory should succeed.
    errno_check(unsafe { libc::rmdir(cpath.as_ptr()) });
    assert!(!path.exists());

    // Removing it again should fail since it no longer exists.
    let err = errno_result(unsafe { libc::rmdir(cpath.as_ptr()) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT);

    // Removing a regular file (instead of a directory) should fail.
    let file_path = utils::prepare_with_content("miri_test_libc_rmdir_file.txt", b"hello");
    let c_file_path = utils::into_c_string(&file_path);
    let err = errno_result(unsafe { libc::rmdir(c_file_path.as_ptr()) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOTDIR);
    fs::remove_file(&file_path).unwrap();
}

fn test_unlink() {
    let path = utils::prepare_with_content("miri_test_libc_unlink.txt", b"hello");
    let cpath = utils::into_c_string(&path);

    // Unlinking an existing file should succeed.
    errno_check(unsafe { libc::unlink(cpath.as_ptr()) });
    assert!(!path.exists());

    // Unlinking it again should fail since it no longer exists.
    let err = errno_result(unsafe { libc::unlink(cpath.as_ptr()) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT);

    let dir_path = utils::prepare("miri_test_libc_unlink");
    fs::create_dir(&dir_path).unwrap();
    let c_dir_path = utils::into_c_string(&dir_path);

    // Unlinking a directory should fail since directories are removed using `rmdir`.
    let err = errno_result(unsafe { libc::unlink(c_dir_path.as_ptr()) }).unwrap_err();
    // Linux `unlink` call sets errno to `EISDIR`,
    // while POSIX specifies `EPERM`, which macOS returns.
    assert!(matches!(err.raw_os_error().unwrap(), libc::EISDIR | libc::EPERM));
    assert!(dir_path.exists());
    fs::remove_dir(&dir_path).unwrap();
}

fn test_symlink() {
    if !utils::have_symlink_permission() {
        return;
    }
    let file_target = utils::prepare_with_content("miri_test_libc_symlink_target.txt", b"hello");
    let c_file_target = utils::into_c_string(&file_target);
    let dir_target = utils::prepare("miri_test_libc_symlink_target_dir");
    let c_dir_target = utils::into_c_string(&dir_target);
    fs::create_dir(&dir_target).unwrap();
    let link = utils::prepare("miri_test_libc_symlink_link");
    let c_link = utils::into_c_string(&link);

    // Test all four combinations: absolute/relative path, file/directory target.
    // A relative target is resolved relative to the directory containing the link,
    // so the file name alone works since `utils::prepare` puts all paths in the same directory.
    let cases = [
        // (target, is_dir)
        (file_target.as_os_str(), false),
        (file_target.file_name().unwrap(), false),
        (dir_target.as_os_str(), true),
        (dir_target.file_name().unwrap(), true),
    ];

    for (target, is_dir) in cases {
        let c_target = utils::into_c_string(target);

        // Creating a symlink should succeed and store `target` exactly as given.
        errno_check(unsafe { libc::symlink(c_target.as_ptr(), c_link.as_ptr()) });
        assert_eq!(fs::read_link(&link).unwrap(), target);

        // Following the link should reach the target.
        assert!(link.exists());
        assert!(if is_dir { link.is_dir() } else { link.is_file() });

        errno_check(unsafe { libc::unlink(c_link.as_ptr()) });
    }

    // Check error when link already exists.
    let err =
        errno_result(unsafe { libc::symlink(c_file_target.as_ptr(), c_file_target.as_ptr()) })
            .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EEXIST);
    let err = errno_result(unsafe { libc::symlink(c_dir_target.as_ptr(), c_dir_target.as_ptr()) })
        .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EEXIST);

    fs::remove_file(&file_target).unwrap();
    fs::remove_dir(&dir_target).unwrap();
}

fn test_ftruncate<T: From<i32>>(
    ftruncate: unsafe extern "C" fn(fd: libc::c_int, length: T) -> libc::c_int,
) {
    // libc::off_t is i32 in target i686-unknown-linux-gnu
    // https://docs.rs/libc/latest/i686-unknown-linux-gnu/libc/type.off_t.html

    let bytes = b"hello";
    let path = utils::prepare("miri_test_libc_fs_ftruncate.txt");
    let mut file = File::create(&path).unwrap();
    file.write_all(bytes).unwrap();
    file.sync_all().unwrap();
    assert_eq!(file.metadata().unwrap().len(), 5);

    let c_path = utils::into_c_string(&path);
    let fd = errno_result(unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR) }).unwrap();

    // Truncate to a bigger size
    errno_check(unsafe { ftruncate(fd, T::from(10)) });
    assert_eq!(file.metadata().unwrap().len(), 10);

    // Write after truncate
    file.write(b"dup").unwrap();
    file.sync_all().unwrap();
    assert_eq!(file.metadata().unwrap().len(), 10);

    // Truncate to smaller size
    errno_check(unsafe { ftruncate(fd, T::from(2)) });
    assert_eq!(file.metadata().unwrap().len(), 2);

    fs::remove_file(&path).unwrap();
}

#[cfg(target_os = "linux")]
fn test_o_tmpfile_flag() {
    use std::os::unix::fs::OpenOptionsExt;

    if !cfg!(miri) {
        return; // checks miri-specific behavior
    }

    let dir_path = utils::prepare("miri_test_fs_dir");
    fs::create_dir(&dir_path).unwrap();
    // test that the `O_TMPFILE` custom flag gracefully errors instead of stopping execution
    let err = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_TMPFILE)
        .open(dir_path)
        .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EOPNOTSUPP);
}

fn test_posix_mkstemp() {
    use std::env;
    use std::ffi::OsStr;
    use std::os::unix::io::FromRawFd;
    use std::path::Path;

    // We want to test `mkstemp` on a relative name, so we cd to a tempdir and later cd back.
    let old_cwd = env::current_dir().unwrap();
    let dir_path = utils::prepare("miri_test_libc_readdir");
    fs::create_dir(&dir_path).expect("create_dir failed");
    env::set_current_dir(&dir_path).unwrap();

    let valid_template = "fooXXXXXX";
    // C needs to own this as `mkstemp(3)` says:
    // "Since it will be modified, `template` must not be a string constant, but
    // should be declared as a character array."
    // There seems to be no `as_mut_ptr` on `CString` so we need to use `into_raw`.
    let ptr = CString::new(valid_template).unwrap().into_raw();
    let fd = errno_result(unsafe { libc::mkstemp(ptr) }).unwrap();
    // Check the filename.
    // Take ownership back in Rust to not leak memory.
    let slice = unsafe { CString::from_raw(ptr) };
    let osstr = OsStr::from_bytes(slice.to_bytes());
    let path: &Path = osstr.as_ref();
    let name = path.to_string_lossy();
    assert!(name.ne("fooXXXXXX"));
    assert!(name.starts_with("foo"));
    assert_eq!(name.len(), 9);
    assert_eq!(
        name.chars().skip(3).filter(char::is_ascii_alphanumeric).collect::<Vec<char>>().len(),
        6
    );
    // Check the file.
    assert_eq!(unsafe { errno_result(libc::fcntl(fd, libc::F_GETFD)).unwrap() }, 0); // no CLOEXEC
    let file = unsafe { File::from_raw_fd(fd) };
    assert!(file.set_len(0).is_ok());
    // Cleanup. Also checks that the filename actually exists.
    drop(file);
    fs::remove_file(path).unwrap();

    // Test invalid inputs. We skip this on native macOS and FreeBSD since those apparently
    // don't bother to validate inputs.
    if cfg!(miri) || !cfg!(any(target_vendor = "apple", target_os = "freebsd")) {
        let invalid_templates = vec!["foo", "barXX", "XXXXXXbaz", "whatXXXXXXever", "X"];
        for t in invalid_templates {
            let ptr = CString::new(t).unwrap().into_raw();
            let err = errno_result(unsafe { libc::mkstemp(ptr) }).unwrap_err();
            assert_eq!(err.raw_os_error().unwrap(), libc::EINVAL);
            // Take ownership back in Rust to not leak memory.
            drop(unsafe { CString::from_raw(ptr) });
        }
    }

    env::set_current_dir(old_cwd).unwrap();
}

/// Test allocating variant of `realpath`.
fn test_posix_realpath_alloc() {
    use std::os::unix::ffi::OsStringExt;

    let buf;
    let path = utils::prepare("miri_test_libc_posix_realpath_alloc");
    let c_path = utils::into_c_string(&path);

    // Create file.
    drop(File::create(&path).unwrap());
    unsafe {
        let r = libc::realpath(c_path.as_ptr(), std::ptr::null_mut());
        assert!(!r.is_null());
        buf = CStr::from_ptr(r).to_bytes().to_vec();
        libc::free(r as *mut _);
    }
    let canonical = PathBuf::from(OsString::from_vec(buf));
    assert_eq!(path.file_name(), canonical.file_name());

    // Cleanup after test.
    fs::remove_file(&path).unwrap();
}

/// Test non-allocating variant of `realpath`.
fn test_posix_realpath_noalloc() {
    use std::ffi::CStr;

    let path = utils::prepare("miri_test_libc_posix_realpath_noalloc");
    let c_path = utils::into_c_string(&path);

    let mut v = vec![0; libc::PATH_MAX as usize];

    // Create file.
    drop(File::create(&path).unwrap());
    unsafe {
        let r = libc::realpath(c_path.as_ptr(), v.as_mut_ptr());
        assert!(!r.is_null());
    }
    let c = unsafe { CStr::from_ptr(v.as_ptr()) };
    let canonical = PathBuf::from(c.to_str().expect("CStr to str"));

    assert_eq!(path.file_name(), canonical.file_name());

    // Cleanup after test.
    fs::remove_file(&path).unwrap();
}

/// Test failure cases for `realpath`.
fn test_posix_realpath_errors() {
    // Test nonexistent path returns an error.
    let c_path = c"./nothing_to_see_here";
    let r = unsafe { libc::realpath(c_path.as_ptr(), std::ptr::null_mut()) };
    assert!(r.is_null());
    assert_eq!(libc_utils::errno(), libc::ENOENT);
}

#[cfg(target_os = "linux")]
fn test_posix_fadvise() {
    use std::io::Write;

    let path = utils::prepare("miri_test_libc_posix_fadvise.txt");

    // Set up an open file
    let mut file = File::create(&path).unwrap();
    let bytes = b"Hello, World!\n";
    file.write(bytes).unwrap();

    // Test calling posix_fadvise on a file.
    let result = unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            0,
            bytes.len().try_into().unwrap(),
            libc::POSIX_FADV_DONTNEED,
        )
    };
    assert_eq!(result, 0);
    drop(file);
    fs::remove_file(&path).unwrap();
}

#[cfg(not(target_os = "macos"))]
fn test_posix_fallocate<T: From<i32>>(
    posix_fallocate: unsafe extern "C" fn(fd: libc::c_int, offset: T, len: T) -> libc::c_int,
) {
    // libc::off_t is i32 in target i686-unknown-linux-gnu
    // https://docs.rs/libc/latest/i686-unknown-linux-gnu/libc/type.off_t.html

    let test_errors = || {
        // invalid fd
        let ret = unsafe { posix_fallocate(42, T::from(0), T::from(10)) };
        assert_eq!(ret, libc::EBADF);

        let path = utils::prepare("miri_test_libc_posix_fallocate_errors.txt");
        let file = File::create(&path).unwrap();

        // invalid offset
        let ret = unsafe { posix_fallocate(file.as_raw_fd(), T::from(-10), T::from(10)) };
        assert_eq!(ret, libc::EINVAL);

        // invalid len
        let ret = unsafe { posix_fallocate(file.as_raw_fd(), T::from(0), T::from(-10)) };
        assert_eq!(ret, libc::EINVAL);

        // fd not writable
        let c_path = utils::into_c_string(path);
        let fd = errno_result(unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) }).unwrap();
        let ret = unsafe { posix_fallocate(fd, T::from(0), T::from(10)) };
        assert_eq!(ret, libc::EBADF);
    };

    let test = || {
        let bytes = b"hello";
        let path = utils::prepare("miri_test_libc_posix_fallocate.txt");
        let mut file = File::create(&path).unwrap();
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
        assert_eq!(file.metadata().unwrap().len(), 5);

        let c_path = utils::into_c_string(&path);
        let fd = errno_result(unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR) }).unwrap();

        // Allocate to a bigger size from offset 0
        let mut res = unsafe { posix_fallocate(fd, T::from(0), T::from(10)) };

        if cfg!(all(not(miri), target_os = "freebsd")) {
            // On native FreeBSD with a ZFS file system `posix_fallocate` isn't implemented
            // and thus always returns EOPNOTSUPP.
            if res == libc::EOPNOTSUPP {
                // We don't have to execute the remaining tests since we'll always get EOPNOTSUPP.
                // Thus, we exit early here.
                return;
            }
        }

        assert_eq!(res, 0);
        assert_eq!(file.metadata().unwrap().len(), 10);

        // Write after allocation
        file.write(b"dup").unwrap();
        file.sync_all().unwrap();
        assert_eq!(file.metadata().unwrap().len(), 10);

        // Can't truncate to a smaller size with possix_fallocate
        res = unsafe { posix_fallocate(fd, T::from(0), T::from(3)) };
        assert_eq!(res, 0);
        assert_eq!(file.metadata().unwrap().len(), 10);

        // Allocate from offset
        res = unsafe { posix_fallocate(fd, T::from(7), T::from(7)) };
        assert_eq!(res, 0);
        assert_eq!(file.metadata().unwrap().len(), 14);

        fs::remove_file(&path).unwrap();
    };

    test_errors();
    test();
}

#[cfg(target_os = "linux")]
fn test_fallocate<T: From<i32>>(
    fallocate: unsafe extern "C" fn(
        fd: libc::c_int,
        mode: libc::c_int,
        offset: T,
        len: T,
    ) -> libc::c_int,
) {
    use libc_utils::{errno_check, errno_result};

    // -- Test errors ---
    // libc::off_t is i32 in target i686-unknown-linux-gnu
    // https://docs.rs/libc/latest/i686-unknown-linux-gnu/libc/type.off_t.html

    // invalid fd
    let err = errno_result(unsafe { fallocate(42, 0, T::from(0), T::from(10)) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EBADF);

    let path = utils::prepare("miri_test_libc_fallocate_errors.txt");
    let file = File::create(&path).unwrap();

    // invalid offset
    let err = errno_result(unsafe { fallocate(file.as_raw_fd(), 0, T::from(-10), T::from(10)) })
        .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EINVAL);

    // invalid len
    let err = errno_result(unsafe { fallocate(file.as_raw_fd(), 0, T::from(0), T::from(-10)) })
        .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EINVAL);

    // fd not writable
    let c_path = utils::into_c_string(path);
    let fd = errno_result(unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) }).unwrap();
    let err = errno_result(unsafe { fallocate(fd, 0, T::from(0), T::from(10)) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EBADF);

    // --- Test correct behaviour ---
    let bytes = b"hello";
    let path = utils::prepare("miri_test_libc_fallocate.txt");
    let mut file = File::create(&path).unwrap();
    file.write_all(bytes).unwrap();
    file.sync_all().unwrap();
    assert_eq!(file.metadata().unwrap().len(), 5);

    let c_path = utils::into_c_string(&path);
    let fd = errno_result(unsafe { libc::open(c_path.as_ptr(), libc::O_RDWR) }).unwrap();

    // Allocate to a bigger size from offset 0
    errno_check(unsafe { fallocate(fd, 0, T::from(0), T::from(10)) });
    assert_eq!(file.metadata().unwrap().len(), 10);

    // Write after allocation
    file.write(b"dup").unwrap();
    file.sync_all().unwrap();
    assert_eq!(file.metadata().unwrap().len(), 10);

    // Can't truncate to a smaller size with fallocate
    errno_check(unsafe { fallocate(fd, 0, T::from(0), T::from(3)) });
    assert_eq!(file.metadata().unwrap().len(), 10);

    // Allocate from offset
    errno_check(unsafe { fallocate(fd, 0, T::from(7), T::from(7)) });
    assert_eq!(file.metadata().unwrap().len(), 14);

    fs::remove_file(&path).unwrap();
}

#[cfg(target_os = "linux")]
fn test_sync_file_range() {
    use std::io::Write;

    let path = utils::prepare("miri_test_libc_sync_file_range.txt");

    // Write to a file.
    let mut file = File::create(&path).unwrap();
    let bytes = b"Hello, World!\n";
    file.write(bytes).unwrap();

    // Test calling sync_file_range on the file.
    errno_check(unsafe {
        libc::sync_file_range(
            file.as_raw_fd(),
            0,
            0,
            libc::SYNC_FILE_RANGE_WAIT_BEFORE
                | libc::SYNC_FILE_RANGE_WRITE
                | libc::SYNC_FILE_RANGE_WAIT_AFTER,
        )
    });
    drop(file);

    // Test calling sync_file_range on a file opened for reading.
    let file = File::open(&path).unwrap();
    errno_check(unsafe {
        libc::sync_file_range(
            file.as_raw_fd(),
            0,
            0,
            libc::SYNC_FILE_RANGE_WAIT_BEFORE
                | libc::SYNC_FILE_RANGE_WRITE
                | libc::SYNC_FILE_RANGE_WAIT_AFTER,
        )
    });
    drop(file);

    fs::remove_file(&path).unwrap();
}

fn test_fsync(fsync: unsafe extern "C" fn(fd: libc::c_int) -> libc::c_int) {
    let path = utils::prepare_with_content("miri-pass-libc-fsync.txt", b"hello");
    let c_path = utils::into_c_string(&path);
    let fd = errno_result(unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY) }).unwrap();

    // Test calling fsync or fdatasync on the file.
    errno_check(unsafe { fsync(fd) });

    // invalid fd
    let err = errno_result(unsafe { fsync(-1) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EBADF);
}

#[cfg(target_os = "linux")]
fn test_copy_file_range() {
    use std::io::{self, Seek, SeekFrom};

    let copy = |fd_in: i32, fd_out: i32, len: usize| {
        errno_result(unsafe {
            libc::copy_file_range(fd_in, ptr::null_mut(), fd_out, ptr::null_mut(), len, 0)
        })
    };
    let copy_syscall = |fd_in: i32, fd_out: i32, len: usize| unsafe {
        errno_result(libc::syscall(
            libc::SYS_copy_file_range,
            fd_in,
            ptr::null_mut::<libc::off_t>(),
            fd_out,
            ptr::null_mut::<libc::off_t>(),
            len,
            0,
        ))
        .map(|n| isize::try_from(n).unwrap())
    };
    // copy until we have copied `len` bytes or hit EOF
    let copy_repeat = |copy: fn(i32, i32, usize) -> io::Result<isize>,
                       fd_in: i32,
                       fd_out: i32,
                       len: usize|
     -> io::Result<usize> {
        let mut copied = 0;
        while copied < len {
            let n = copy(fd_in, fd_out, len - copied)?;
            if n == 0 {
                break;
            }
            copied += n as usize;
        }
        Ok(copied)
    };

    let src_path =
        utils::prepare_with_content("miri_test_libc_copy_file_range_src.txt", b"Hello, World!\n");
    let dst_path = utils::prepare("miri_test_libc_copy_file_range_dst.txt");
    let mut src = File::open(&src_path).unwrap();
    let mut dst = File::create(&dst_path).unwrap();

    // Copying starts at the current file positions and advances both of them.
    src.seek(SeekFrom::Start(7)).unwrap();
    dst.write_all(b"Hi ").unwrap();
    // Asking for more bytes than are left copies up to the end of the input.
    assert_eq!(copy_repeat(copy, src.as_raw_fd(), dst.as_raw_fd(), 100).unwrap(), 7);
    assert_eq!(src.stream_position().unwrap(), 14);
    assert_eq!(dst.stream_position().unwrap(), 10);
    assert_eq!(fs::read(&dst_path).unwrap(), b"Hi World!\n");

    // Same file, overlapping ranges.
    // Using the syscall here, for a change.
    dst.rewind().unwrap();
    let dst2 = File::open(&dst_path).unwrap();
    let err = copy_syscall(dst2.as_raw_fd(), dst.as_raw_fd(), 5).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
    // Same file, non-overlapping ranges.
    dst.seek(SeekFrom::Current(5)).unwrap();
    assert_eq!(copy_repeat(copy_syscall, dst2.as_raw_fd(), dst.as_raw_fd(), 3).unwrap(), 3);
    assert_eq!(fs::read(&dst_path).unwrap(), b"Hi WoHi !\n");
    drop(dst2);

    // Invalid file descriptors.
    let err = copy(-1, -1, 1).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EBADF));

    // Directories.
    let dir = errno_result(unsafe {
        libc::open(utils::into_c_string(utils::tmp()).as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY)
    })
    .unwrap();
    let err = copy(dir, dst.as_raw_fd(), 1).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EISDIR));
    let err = copy(src.as_raw_fd(), dir, 1).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EISDIR));
    errno_check(unsafe { libc::close(dir) });

    // Other non-regular files.
    let mut pipe = [0; 2];
    errno_check(unsafe { libc::pipe(pipe.as_mut_ptr()) });
    let err = copy(src.as_raw_fd(), pipe[1], 1).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
    // The file type is checked before the access mode: the read end is not writable either.
    let err = copy(src.as_raw_fd(), pipe[0], 1).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
    errno_check(unsafe { libc::close(pipe[0]) });
    errno_check(unsafe { libc::close(pipe[1]) });

    // Wrong access modes.
    let write_only = fs::OpenOptions::new().write(true).open(&src_path).unwrap();
    let err = copy(write_only.as_raw_fd(), dst.as_raw_fd(), 1).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EBADF));
    let read_only = File::open(&dst_path).unwrap();
    let err = copy(src.as_raw_fd(), read_only.as_raw_fd(), 1).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EBADF));
    let append = fs::OpenOptions::new().append(true).open(&dst_path).unwrap();
    let err = copy(src.as_raw_fd(), append.as_raw_fd(), 1).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EBADF));
    drop((write_only, read_only, append));

    drop((src, dst));
    fs::remove_file(&src_path).unwrap();
    fs::remove_file(&dst_path).unwrap();
}

fn test_fstat() {
    use std::os::unix::io::AsRawFd;

    let path = utils::prepare_with_content("miri_test_libc_fstat.txt", b"hello");
    let file = File::open(&path).unwrap();
    let fd = file.as_raw_fd();

    let mut stat = MaybeUninit::<libc::stat>::uninit();
    errno_check(unsafe { libc::fstat(fd, stat.as_mut_ptr()) });
    let stat = unsafe { stat.assume_init_ref() };

    assert_eq!(stat.st_mode & libc::S_IFMT, libc::S_IFREG);
    assert_eq!(
        stat.st_mode & libc::S_IRWXU,
        libc::S_IWUSR | libc::S_IRUSR,
        "owner should be able to read & write"
    );
    assert_eq!(stat.st_size, 5);

    // Ensure fstat64 also works.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let mut stat = MaybeUninit::<libc::stat64>::uninit();
        errno_check(unsafe { libc::fstat64(fd, stat.as_mut_ptr()) });
        let stat = unsafe { stat.assume_init_ref() };

        assert_eq!(stat.st_mode & libc::S_IFMT, libc::S_IFREG);
        assert_ne!(stat.st_mode & libc::S_IRUSR, 0, "owner should be able to read");
        assert_eq!(stat.st_size, 5);
    }

    // Check that all fields are initialized.
    check_stat_fields(stat);

    fs::remove_file(&path).unwrap();

    // Test it on a pipe as well.
    unsafe {
        let mut fds = [0; 2];
        errno_check(libc::pipe(fds.as_mut_ptr()));

        let mut stat = MaybeUninit::<libc::stat>::uninit();
        errno_check(libc::fstat(fds[0], stat.as_mut_ptr()));
        let stat = stat.assume_init_ref();

        assert_eq!(stat.st_mode & libc::S_IFMT, libc::S_IFIFO);
        if cfg!(target_os = "freebsd") {
            // FIXME: Seems like FreeBSD does not set permissions for non-file-backed FDs.
            // Miri currently gets this wrong.
            // assert_eq!(stat.st_mode & !libc::S_IFMT, 0, "no permission should be set");
        } else {
            assert_ne!(stat.st_mode & libc::S_IRUSR, 0, "owner should be able to read");
        }
        assert_eq!(stat.st_size, 0);

        errno_check(libc::close(fds[0]));
        errno_check(libc::close(fds[1]));
    }

    // And test it on the standard FDs.
    for fd in [0, 1, 2] {
        let mut stat = MaybeUninit::<libc::stat>::uninit();
        errno_check(unsafe { libc::fstat(fd, stat.as_mut_ptr()) });
        let stat = unsafe { stat.assume_init_ref() };

        // This is IFCHR when running on the terminal and IFIFO when running in ui_test.
        assert!(matches!(stat.st_mode & libc::S_IFMT, libc::S_IFCHR | libc::S_IFIFO));
    }
}

fn test_fstatat() {
    let testdir = utils::prepare("miri_test_fstatat");
    fs::create_dir(&testdir).unwrap();
    let filename = "file.txt";
    let cfilename = c"file.txt";
    fs::write(testdir.join(filename), b"hello").unwrap();
    let absfilename = testdir.join(filename);
    let cabsfilename = utils::into_c_string(&absfilename);
    assert!(absfilename.is_absolute());

    let checkstat = |stat: &libc::stat| {
        assert_eq!(stat.st_mode & libc::S_IFMT, libc::S_IFREG);
        assert_ne!(stat.st_mode & libc::S_IRUSR, 0, "owner should be able to read");
        assert_eq!(stat.st_size, 5);
        check_stat_fields(stat);
    };

    // Relative to working directory.
    let old_cwd = env::current_dir().unwrap();
    env::set_current_dir(&testdir).unwrap();
    let mut stat = MaybeUninit::<libc::stat>::uninit();
    errno_check(unsafe { libc::fstatat(libc::AT_FDCWD, cfilename.as_ptr(), stat.as_mut_ptr(), 0) });
    checkstat(unsafe { stat.assume_init_ref() });
    env::set_current_dir(old_cwd).unwrap();

    // Absolute path, dirfd is ignored.
    let mut stat = MaybeUninit::<libc::stat>::uninit();
    errno_check(unsafe {
        libc::fstatat(
            999, // dirfd
            cabsfilename.as_ptr(),
            stat.as_mut_ptr(),
            0, // flags
        )
    });
    checkstat(unsafe { stat.assume_init_ref() });

    // Relative to dirfd.
    let dirfd = errno_result(unsafe {
        libc::open(utils::into_c_string(&testdir).as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY)
    })
    .unwrap();
    let mut stat = MaybeUninit::<libc::stat>::uninit();
    errno_check(unsafe { libc::fstatat(dirfd, cfilename.as_ptr(), stat.as_mut_ptr(), 0) });
    checkstat(unsafe { stat.assume_init_ref() });

    // Relative to bogus FD that's not a dir.
    let err = errno_result(unsafe { libc::fstatat(0, cfilename.as_ptr(), stat.as_mut_ptr(), 0) })
        .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOTDIR, "unexpected errno: {err}");
    let fd = errno_result(unsafe { libc::open(cabsfilename.as_ptr(), libc::O_RDONLY) }).unwrap();
    let err = errno_result(unsafe { libc::fstatat(fd, cfilename.as_ptr(), stat.as_mut_ptr(), 0) })
        .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOTDIR, "unexpected errno: {err}");
    errno_check(unsafe { libc::close(fd) });
    let err = errno_result(unsafe { libc::fstatat(fd, cfilename.as_ptr(), stat.as_mut_ptr(), 0) })
        .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EBADF, "unexpected errno: {err}");

    // Empty path errors. (We do not support AT_EMPTY_PATH.)
    let err =
        errno_result(unsafe { libc::fstatat(libc::AT_FDCWD, c"".as_ptr(), stat.as_mut_ptr(), 0) })
            .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT, "unexpected errno: {err}");

    if utils::have_symlink_permission() {
        // Symlink following.
        let linkname = testdir.join("link");
        fs::symlink(&absfilename, &linkname).unwrap();
        let mut stat = MaybeUninit::<libc::stat>::uninit();
        errno_check(unsafe { libc::fstatat(dirfd, c"link".as_ptr(), stat.as_mut_ptr(), 0) });
        checkstat(unsafe { stat.assume_init_ref() });
        let mut stat = MaybeUninit::<libc::stat>::uninit();
        errno_check(unsafe {
            libc::fstatat(dirfd, c"link".as_ptr(), stat.as_mut_ptr(), libc::AT_SYMLINK_NOFOLLOW)
        });
        let stat = unsafe { stat.assume_init_ref() };
        assert_eq!(stat.st_mode & libc::S_IFMT, libc::S_IFLNK); // not S_IFREG!
        assert_ne!(stat.st_mode & libc::S_IRUSR, 0, "owner should be able to read");
        check_stat_fields(stat);
    }

    errno_check(unsafe { libc::close(dirfd) });
}

fn test_stat() {
    let path = utils::prepare_with_content("miri_test_libc_stat.txt", b"hello");
    let path = if utils::have_symlink_permission() {
        // Also make sure we *do* follow symlinks.
        let symlink_path = utils::prepare("miri_test_libc_lstat_symlink.txt");
        fs::symlink(&path, &symlink_path).unwrap();
        symlink_path
    } else {
        // Backup plan: just open the file directly.
        path
    };

    let cpath = utils::into_c_string(&path);

    let mut stat = MaybeUninit::<libc::stat>::uninit();
    errno_check(unsafe { libc::stat(cpath.as_ptr(), stat.as_mut_ptr()) });
    let stat = unsafe { stat.assume_init_ref() };

    assert_eq!(stat.st_mode & libc::S_IFMT, libc::S_IFREG);
    assert_ne!(stat.st_mode & libc::S_IRUSR, 0, "owner should be able to read");
    assert_eq!(stat.st_size, 5);

    // Check that all fields are initialized.
    check_stat_fields(stat);

    fs::remove_file(&path).unwrap();
}

fn test_lstat() {
    if !utils::have_symlink_permission() {
        return;
    }

    let path = utils::prepare_with_content("miri_test_libc_lstat.txt", b"hello");
    let symlink_path = utils::prepare("miri_test_libc_lstat_symlink.txt");
    fs::symlink(&path, &symlink_path).unwrap();

    let cpath = utils::into_c_string(&symlink_path);

    let mut stat = MaybeUninit::<libc::stat>::uninit();
    errno_check(unsafe { libc::lstat(cpath.as_ptr(), stat.as_mut_ptr()) });
    let stat = unsafe { stat.assume_init_ref() };

    assert_eq!(stat.st_mode & libc::S_IFMT, libc::S_IFLNK);
    assert_ne!(stat.st_mode & libc::S_IRUSR, 0, "owner should be able to read");

    // Check that all fields are initialized.
    check_stat_fields(stat);

    fs::remove_file(&symlink_path).unwrap();
    fs::remove_file(&path).unwrap();
}

fn test_futimens() {
    use std::time::{SystemTime, UNIX_EPOCH};

    let path = utils::prepare_with_content("miri_test_libc_futimens.txt", b"hello");
    let file = File::options().write(true).open(&path).unwrap();
    let fd = file.as_raw_fd();

    // Reads back the file's (access, modification) times as `(sec, nsec)` pairs via `fstat`.
    let get_times = || {
        let mut stat = MaybeUninit::<libc::stat>::uninit();
        errno_check(unsafe { libc::fstat(fd, stat.as_mut_ptr()) });
        let stat = unsafe { stat.assume_init_ref() };
        ((stat.st_atime, stat.st_atime_nsec), (stat.st_mtime, stat.st_mtime_nsec))
    };

    // Setting both timestamps round-trips, including sub-second precision. We use 100ms since the
    // coarsest clock any host rounds to is Windows/NTFS's 100ns.
    let times = [
        libc::timespec { tv_sec: 1_000_000_000, tv_nsec: 100_000_000 },
        libc::timespec { tv_sec: 1_234_567_890, tv_nsec: 200_000_000 },
    ];
    errno_check(unsafe { libc::futimens(fd, times.as_ptr()) });
    assert_eq!(get_times(), ((1_000_000_000, 100_000_000), (1_234_567_890, 200_000_000)));

    // `UTIME_OMIT` leaves the access time unchanged while updating the modification time.
    let times = [
        libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_OMIT },
        libc::timespec { tv_sec: 2_000_000_000, tv_nsec: 0 },
    ];
    errno_check(unsafe { libc::futimens(fd, times.as_ptr()) });
    assert_eq!(get_times(), ((1_000_000_000, 100_000_000), (2_000_000_000, 0)));

    // `UTIME_NOW` sets a timestamp to the current time (here for access, alongside `UTIME_OMIT`).
    let before = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
    let times = [
        libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_NOW },
        libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_OMIT },
    ];
    errno_check(unsafe { libc::futimens(fd, times.as_ptr()) });
    let (atime, mtime) = get_times();
    assert!(atime.0 as u64 >= before);
    assert_eq!(mtime, (2_000_000_000, 0));

    // A NULL `times` pointer sets both timestamps to the current time.
    errno_check(unsafe { libc::futimens(fd, std::ptr::null()) });
    let (atime, mtime) = get_times();
    assert!(atime.0 as u64 >= before);
    assert!(mtime.0 as u64 >= before);

    // An out-of-range `tv_nsec` fails with `EINVAL`, in either slot, and changes nothing.
    // Native macOS does not error here.
    if cfg!(miri) || cfg!(not(target_vendor = "apple")) {
        let (atime, mtime) = get_times();
        for (atime_nsec, mtime_nsec) in [(1_000_000_000, 0), (0, 1_000_000_000)] {
            let invalid_times = [
                libc::timespec { tv_sec: 1, tv_nsec: atime_nsec },
                libc::timespec { tv_sec: 1, tv_nsec: mtime_nsec },
            ];
            let err =
                errno_result(unsafe { libc::futimens(fd, invalid_times.as_ptr()) }).unwrap_err();
            assert_eq!(err.raw_os_error().unwrap(), libc::EINVAL);
        }
        assert_eq!(get_times(), (atime, mtime));
    }

    // A bad file descriptor fails with `EBADF`.
    let err = errno_result(unsafe { libc::futimens(-1, times.as_ptr()) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EBADF);

    fs::remove_file(&path).unwrap();
}

fn test_utimensat() {
    use std::time::{SystemTime, UNIX_EPOCH};

    let path = utils::prepare_with_content("miri_test_libc_utimensat.txt", b"hello");
    let cpath = utils::into_c_string(&path);

    // Reads back a path's (access, modification) times as `(sec, nsec)` pairs via `fstatat`.
    let get_times = |cpath: &CStr, flags: libc::c_int| {
        let mut stat = MaybeUninit::<libc::stat>::uninit();
        errno_check(unsafe {
            libc::fstatat(libc::AT_FDCWD, cpath.as_ptr(), stat.as_mut_ptr(), flags)
        });
        let stat = unsafe { stat.assume_init_ref() };
        ((stat.st_atime, stat.st_atime_nsec), (stat.st_mtime, stat.st_mtime_nsec))
    };

    // Setting both timestamps round-trips, including sub-second precision. We use 100ms since the
    // coarsest clock any host rounds to is Windows/NTFS's 100ns.
    let times = [
        libc::timespec { tv_sec: 1_000_000_000, tv_nsec: 100_000_000 },
        libc::timespec { tv_sec: 1_234_567_890, tv_nsec: 200_000_000 },
    ];
    errno_check(unsafe { libc::utimensat(libc::AT_FDCWD, cpath.as_ptr(), times.as_ptr(), 0) });
    assert_eq!(get_times(&cpath, 0), ((1_000_000_000, 100_000_000), (1_234_567_890, 200_000_000)));

    // `UTIME_OMIT` leaves the access time unchanged while updating the modification time.
    // An absolute path makes the dirfd irrelevant.
    let times = [
        libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_OMIT },
        libc::timespec { tv_sec: 2_000_000_000, tv_nsec: 0 },
    ];
    assert!(path.is_absolute());
    errno_check(unsafe {
        libc::utimensat(/* dirfd */ 999, cpath.as_ptr(), times.as_ptr(), 0)
    });
    assert_eq!(get_times(&cpath, 0), ((1_000_000_000, 100_000_000), (2_000_000_000, 0)));

    // `UTIME_NOW` sets a timestamp to the current time (here for access, alongside `UTIME_OMIT`).
    let before = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
    let now_times = [
        libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_NOW },
        libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_OMIT },
    ];
    errno_check(unsafe { libc::utimensat(libc::AT_FDCWD, cpath.as_ptr(), now_times.as_ptr(), 0) });
    let (atime, mtime) = get_times(&cpath, 0);
    assert!(atime.0 as u64 >= before);
    assert_eq!(mtime, (2_000_000_000, 0));

    // A NULL `times` pointer sets both timestamps to the current time.
    errno_check(unsafe { libc::utimensat(libc::AT_FDCWD, cpath.as_ptr(), ptr::null(), 0) });
    let (atime, mtime) = get_times(&cpath, 0);
    assert!(atime.0 as u64 >= before);
    assert!(mtime.0 as u64 >= before);

    // A relative path with `AT_FDCWD` is resolved against the working directory.
    let old_cwd = env::current_dir().unwrap();
    env::set_current_dir(path.parent().unwrap()).unwrap();
    let crelpath = CString::new(path.file_name().unwrap().as_bytes()).unwrap();
    errno_check(unsafe { libc::utimensat(libc::AT_FDCWD, crelpath.as_ptr(), times.as_ptr(), 0) });
    env::set_current_dir(old_cwd).unwrap();
    assert_eq!(get_times(&cpath, 0).1, (2_000_000_000, 0));

    // With `AT_SYMLINK_NOFOLLOW`, the symlink itself is updated rather than its target.
    if utils::have_symlink_permission() {
        let symlink_path = utils::prepare("miri_test_libc_utimensat_symlink.txt");
        std::os::unix::fs::symlink(&path, &symlink_path).unwrap();
        let csymlink = utils::into_c_string(&symlink_path);

        let symlink_times = [
            libc::timespec { tv_sec: 1_500_000_000, tv_nsec: 0 },
            libc::timespec { tv_sec: 1_600_000_000, tv_nsec: 0 },
        ];
        errno_check(unsafe {
            libc::utimensat(
                libc::AT_FDCWD,
                csymlink.as_ptr(),
                symlink_times.as_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        });
        assert_eq!(get_times(&csymlink, libc::AT_SYMLINK_NOFOLLOW).1, (1_600_000_000, 0));
        assert_eq!(get_times(&cpath, 0).1, (2_000_000_000, 0));

        // Without the flag, the symlink is followed.
        errno_check(unsafe {
            libc::utimensat(libc::AT_FDCWD, csymlink.as_ptr(), symlink_times.as_ptr(), 0)
        });
        assert_eq!(get_times(&csymlink, libc::AT_SYMLINK_NOFOLLOW).1, (1_600_000_000, 0));
        assert_eq!(get_times(&cpath, 0), ((1_500_000_000, 0), (1_600_000_000, 0)));

        fs::remove_file(&symlink_path).unwrap();
    }

    // An out-of-range `tv_nsec` fails with `EINVAL`, in either slot, and changes nothing.
    // Native macOS does not error here.
    if cfg!(miri) || cfg!(not(target_vendor = "apple")) {
        let before_invalid = get_times(&cpath, 0);
        let invalid_times = [
            libc::timespec { tv_sec: 1, tv_nsec: 0 },
            libc::timespec { tv_sec: 1, tv_nsec: 1_000_000_000 },
        ];
        let err = errno_result(unsafe {
            libc::utimensat(libc::AT_FDCWD, cpath.as_ptr(), invalid_times.as_ptr(), 0)
        })
        .unwrap_err();
        assert_eq!(err.raw_os_error().unwrap(), libc::EINVAL);
        assert_eq!(get_times(&cpath, 0), before_invalid);
    }

    fs::remove_file(&path).unwrap();

    // A missing file fails with `ENOENT`.
    let err =
        errno_result(unsafe { libc::utimensat(libc::AT_FDCWD, cpath.as_ptr(), times.as_ptr(), 0) })
            .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT);

    // A NULL path fails with `EFAULT`, or with `EINVAL` on glibc before 2.41.
    let err =
        errno_result(unsafe { libc::utimensat(libc::AT_FDCWD, ptr::null(), times.as_ptr(), 0) })
            .unwrap_err();
    assert!(matches!(err.raw_os_error().unwrap(), libc::EFAULT | libc::EINVAL));

    // With both timestamps `UTIME_OMIT` there is nothing to update, so Linux does not even look
    // at the path. Other systems may still report the missing file.
    let omit_times = [
        libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_OMIT },
        libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_OMIT },
    ];
    let res = errno_result(unsafe {
        libc::utimensat(libc::AT_FDCWD, c"doesnotexist".as_ptr(), omit_times.as_ptr(), 0)
    });
    if cfg!(target_os = "linux") {
        res.expect("utimensat with UTIME_OMIT for both timestamps should always succeed on Linux");
    } else {
        assert!(res.is_ok_or(|e| e.raw_os_error().unwrap() == libc::ENOENT));
    }
}

fn test_isatty() {
    // Testing whether our isatty shim returns the right value would require controlling whether
    // these streams are actually TTYs, which is hard.
    // For now, we just check that these calls are supported at all.
    unsafe {
        libc::isatty(libc::STDIN_FILENO);
        libc::isatty(libc::STDOUT_FILENO);
        libc::isatty(libc::STDERR_FILENO);

        // But when we open a file, it is definitely not a TTY.
        let path = utils::prepare("miri_notatty.txt");
        let file = File::create(&path).unwrap();

        assert_eq!(libc::isatty(file.as_raw_fd()), 0);
        assert_eq!(libc_utils::errno(), libc::ENOTTY);

        // Cleanup after test.
        drop(file);
        fs::remove_file(&path).unwrap();
    }
}

// Defines flags for testing, and a string description of them for error messages.
macro_rules! flag_with_str {
    ($flag:expr) => {
        ($flag, stringify!($flag))
    };
}

fn test_getfl() {
    let path = utils::prepare("miri-test-getfl.txt");
    let cpath = utils::into_c_string(&path);

    // Flags that only have an effect when the file is opened are typically not preserved for GETFL.
    // However, Linux preserves NOFOLLOW and DIRECTORY, and nobody preserves CLOEXEC (because that
    // is a per-file-descriptor flag for GETFD, not GETFL).
    // POSIX seems silent on the matter, so we match the BSDs and preserve as little as necessary.
    let non_preserved_flags = libc::O_CREAT
        | libc::O_EXCL
        | libc::O_TRUNC
        | libc::O_CLOEXEC
        | if cfg!(miri) || cfg!(not(target_os = "linux")) {
            libc::O_NOFOLLOW | libc::O_DIRECTORY
        } else {
            0
        };

    let test_flags = [
        flag_with_str!(libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL),
        flag_with_str!(libc::O_RDONLY),
        flag_with_str!(libc::O_RDWR | libc::O_CREAT),
        flag_with_str!(libc::O_WRONLY | libc::O_APPEND),
        flag_with_str!(libc::O_RDONLY | libc::O_APPEND),
        flag_with_str!(libc::O_RDWR | libc::O_NOFOLLOW),
        flag_with_str!(libc::O_RDWR | libc::O_CLOEXEC),
        flag_with_str!(libc::O_RDWR | libc::O_TRUNC),
    ];
    let test_flags_dir = [
        flag_with_str!(libc::O_RDONLY),
        flag_with_str!(libc::O_RDONLY | libc::O_DIRECTORY),
        flag_with_str!(libc::O_RDONLY | libc::O_NOFOLLOW),
    ];
    #[allow(unused_parens)]
    let relevant_bits = if cfg!(any(target_os = "linux", target_vendor = "apple")) {
        // On Linux and macOS, the flags returned by GETFL contain "junk" that std/the kernel adds:
        // - On Linux x86_32, Miri always uses largefile mode, so we see that flag.
        // - On native Linux x86_64, we see an 0x8000. Apparently that's the kernel value for
        //   O_LARGEFILE, even though glibc says O_LARGEFILE is 0 as it is enabled by default.
        // - On native macOS aarch64, we see an 0x10000. No idea what that is.
        // So we do not check the full flag, just the bits that correspond to the named options used
        // above. For that purpose, compute a bitwise `|` of all flags in the list.
        test_flags
            .iter()
            .chain(&test_flags_dir)
            .fold(libc::O_ACCMODE, |acc, (flag, _desc)| (acc | flag))
    } else {
        // For other systems, test all bits.
        !0
    };

    for (flag, desc) in test_flags {
        let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), flag, 0o666) })
            .unwrap_or_else(|err| panic!("failed to open file with flags `{desc}`: {err:?}"));
        let got_flags = errno_result(unsafe { libc::fcntl(fd, libc::F_GETFL) }).unwrap();
        assert_eq!(
            got_flags & relevant_bits,
            flag & !non_preserved_flags,
            "flags `{desc}` did not get preserved in the expected way\n\
            got relevant bits: {:#x} ({got_flags:#x} & {relevant_bits:#x})\n\
            expected preserved bits: {:#x} ({flag:#x} & !{non_preserved_flags:#x})",
            got_flags & relevant_bits,
            flag & !non_preserved_flags,
        );
        errno_check(unsafe { libc::close(fd) });
    }

    // Also test it on a directory.
    let cdir = utils::into_c_string(path.parent().unwrap());
    for (flag, desc) in test_flags_dir {
        let fd = errno_result(unsafe { libc::open(cdir.as_ptr(), flag) }).unwrap();
        let got_flags = errno_result(unsafe { libc::fcntl(fd, libc::F_GETFL) }).unwrap();
        assert_eq!(
            got_flags & relevant_bits,
            flag & !non_preserved_flags,
            "flags `{desc}` did not get preserved in the expected way\n\
            got relevant bits: {:#x} ({got_flags:#x} & {relevant_bits:#x})\n\
            expected preserved bits: {:#x} ({flag:#x} & !{non_preserved_flags:#x})",
            got_flags & relevant_bits,
            flag & !non_preserved_flags,
        );
        errno_check(unsafe { libc::close(fd) });
    }

    // We can only test explicit O_LARGEFILE handling on 32bit Linux (because the constant is 0
    // on 64bit Linux but a flag is added anyway).
    #[cfg(all(target_arch = "x86", target_os = "linux"))]
    {
        let flag = libc::O_RDWR | libc::O_LARGEFILE;
        let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), flag) }).unwrap();
        let got_flags = errno_result(unsafe { libc::fcntl(fd, libc::F_GETFL) }).unwrap();
        assert_eq!(flag, got_flags);
    }
}

fn test_read_and_uninit() {
    {
        // We test that libc::read initializes its buffer.
        let path = utils::prepare_with_content("miri-pass-libc-read-and-uninit.txt", &[1u8, 2, 3]);
        let cpath = utils::into_c_string(path);
        unsafe {
            let fd = errno_result(libc::open(cpath.as_ptr(), libc::O_RDONLY)).unwrap();
            let mut buf: MaybeUninit<u8> = MaybeUninit::uninit();
            assert_eq!(libc::read(fd, buf.as_mut_ptr().cast::<std::ffi::c_void>(), 1), 1);
            let buf = buf.assume_init();
            assert_eq!(buf, 1);
            errno_check(libc::close(fd));
            errno_check(libc::unlink(cpath.as_ptr()));
        }
    }
    {
        // We test that if we requested to read 4 bytes, but actually read 3 bytes, then
        // 3 bytes (not 4) will be overwritten, and remaining byte will be left as-is.
        let data = [1u8, 2, 3];
        let path = utils::prepare_with_content("miri-pass-libc-read-and-uninit-2.txt", &data);
        let cpath = utils::into_c_string(&path);
        unsafe {
            let fd = errno_result(libc::open(cpath.as_ptr(), libc::O_RDONLY)).unwrap();
            let mut buf = [42u8; 5];
            let res = libc::read(fd, buf.as_mut_ptr().cast::<std::ffi::c_void>(), 4);
            assert!(res > 0 && res < 4);
            for i in 0..buf.len() {
                assert_eq!(
                    buf[i],
                    if i < res as usize { data[i] } else { 42 },
                    "wrong result at pos {i}"
                );
            }
            errno_check(libc::close(fd));
        }
        fs::remove_file(&path).unwrap();
    }
}

fn test_cloexec() {
    let path = utils::prepare_with_content("miri_test_libc_ioctl.txt", &[]);
    let name = utils::into_c_string(path);

    unsafe {
        let fd = errno_result(libc::open(name.as_ptr(), libc::O_RDONLY)).unwrap();
        assert_eq!(errno_result(libc::fcntl(fd, libc::F_GETFD)).unwrap(), 0);
        // Toggle flag via SETFD.
        errno_check(libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC));
        assert_eq!(errno_result(libc::fcntl(fd, libc::F_GETFD)).unwrap(), libc::FD_CLOEXEC);
        errno_check(libc::fcntl(fd, libc::F_SETFD, 0));
        assert_eq!(errno_result(libc::fcntl(fd, libc::F_GETFD)).unwrap(), 0);
        // Toogle flag via ioctl. Not supported on Solarish.
        if !cfg!(any(target_os = "illumos", target_os = "solaris")) {
            errno_check(libc::ioctl(fd, libc::FIOCLEX));
            assert_eq!(errno_result(libc::fcntl(fd, libc::F_GETFD)).unwrap(), libc::FD_CLOEXEC);
            errno_check(libc::ioctl(fd, libc::FIONCLEX));
            assert_eq!(errno_result(libc::fcntl(fd, libc::F_GETFD)).unwrap(), 0);
        }

        // Ensure that the flag is per file descriptor, not per file description.
        errno_check(libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC));
        let fd2 = errno_result(libc::dup(fd)).unwrap();
        // Initially this is unset even if the original had it set.
        assert_eq!(errno_result(libc::fcntl(fd, libc::F_GETFD)).unwrap(), libc::FD_CLOEXEC);
        assert_eq!(errno_result(libc::fcntl(fd2, libc::F_GETFD)).unwrap(), 0);
        // Toggle fd2.
        errno_check(libc::fcntl(fd2, libc::F_SETFD, libc::FD_CLOEXEC));
        assert_eq!(errno_result(libc::fcntl(fd2, libc::F_GETFD)).unwrap(), libc::FD_CLOEXEC);
        errno_check(libc::fcntl(fd2, libc::F_SETFD, 0));
        assert_eq!(errno_result(libc::fcntl(fd2, libc::F_GETFD)).unwrap(), 0);
        // fd is unchanged.
        assert_eq!(errno_result(libc::fcntl(fd, libc::F_GETFD)).unwrap(), libc::FD_CLOEXEC);

        // Via fcntl we can control CLOEXEC for the new FD.
        let fd3 = errno_result(libc::fcntl(fd, libc::F_DUPFD, 0)).unwrap();
        assert_eq!(errno_result(libc::fcntl(fd3, libc::F_GETFD)).unwrap(), 0);
        let fd4 = errno_result(libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0)).unwrap();
        assert_eq!(errno_result(libc::fcntl(fd4, libc::F_GETFD)).unwrap(), libc::FD_CLOEXEC);

        errno_check(libc::close(fd));
        errno_check(libc::close(fd2));
        errno_check(libc::close(fd3));
        errno_check(libc::close(fd4));

        // Test bad FD. 100 surely is an invalid FD.
        errno_check_err!(libc::fcntl(100, libc::F_GETFD), libc::EBADF);
        errno_check_err!(libc::fcntl(100, libc::F_SETFD, 0), libc::EBADF);
        if !cfg!(any(target_os = "illumos", target_os = "solaris")) {
            errno_check_err!(libc::ioctl(100, libc::FIOCLEX), libc::EBADF);
        }
    }
}

fn test_opendir_closedir() {
    // dir should exist
    let path = utils::prepare("miri_test_libc_opendir_closedir");
    fs::create_dir(&path).expect("create_dir failed");
    let cpath = utils::into_c_string(&path);
    let dir: *mut libc::DIR = unsafe { libc::opendir(cpath.as_ptr()) };
    assert!(!dir.is_null());
    errno_check(unsafe { libc::closedir(dir) });

    // dir should not exist
    fs::remove_dir(&path).unwrap();
    let dir: *mut libc::DIR = unsafe { libc::opendir(cpath.as_ptr()) };
    assert!(dir.is_null());
    assert_eq!(libc_utils::errno(), libc::ENOENT);

    // open normal file as dir should fail
    let file_path = utils::prepare_with_content("miri_test_not_a_dir.txt", b"hello");
    let cfile = utils::into_c_string(&file_path);
    let dir: *mut libc::DIR = unsafe { libc::opendir(cfile.as_ptr()) };
    assert!(dir.is_null());
    assert_eq!(libc_utils::errno(), libc::ENOTDIR);
    fs::remove_file(&file_path).unwrap();
}

fn test_readdir() {
    let dir_path = utils::prepare("miri_test_libc_readdir");
    fs::create_dir(&dir_path).ok();

    // Create test files & dir
    fs::write(dir_path.join("file.txt"), b"content").unwrap();
    fs::create_dir(dir_path.join("dir")).unwrap();
    fs::symlink("file.txt", dir_path.join("link1")).unwrap();
    fs::symlink("dir", dir_path.join("link2")).unwrap();

    let c_path = utils::into_c_string(&dir_path);

    unsafe {
        let dirp = libc::opendir(c_path.as_ptr());
        assert!(!dirp.is_null());
        let mut entries = Vec::new();
        loop {
            let entry_ptr = libc::readdir(dirp);
            if entry_ptr.is_null() {
                break;
            }
            let name_ptr = std::ptr::addr_of!((*entry_ptr).d_name) as *const libc::c_char;
            let name = CStr::from_ptr(name_ptr);
            let name_str = name.to_string_lossy();

            // Check d_type field, if it exists.
            #[cfg(not(any(target_os = "solaris", target_os = "illumos")))]
            {
                let type_ = (*entry_ptr).d_type;
                if type_ != libc::DT_UNKNOWN {
                    match &*name_str {
                        "." | ".." | "dir" => assert_eq!(type_, libc::DT_DIR),
                        "file.txt" => assert_eq!(type_, libc::DT_REG),
                        "link1" | "link2" => assert_eq!(type_, libc::DT_LNK),
                        _ => panic!("unexpected filename {name_str:?}"),
                    }
                }
            }

            entries.push(name_str.into_owned());
        }
        errno_check(libc::closedir(dirp));
        entries.sort();
        assert_eq!(&entries, &[".", "..", "dir", "file.txt", "link1", "link2"]);
    }

    // On Linux, also test `readdir64`.
    // Apparently, mixing `readdir` and `readdir64` on the same `DIR` is a bad idea;
    // it breaks when run natively.
    #[cfg(target_os = "linux")]
    unsafe {
        let dirp = libc::opendir(c_path.as_ptr());
        assert!(!dirp.is_null());
        let mut entries = Vec::new();
        loop {
            let entry_ptr = libc::readdir64(dirp);
            if entry_ptr.is_null() {
                break;
            }
            let name_ptr = std::ptr::addr_of!((*entry_ptr).d_name) as *const libc::c_char;
            let name = CStr::from_ptr(name_ptr);
            let name_str = name.to_string_lossy();

            // Check d_type field, if it exists.
            #[cfg(not(any(target_os = "solaris", target_os = "illumos")))]
            {
                let type_ = (*entry_ptr).d_type;
                if type_ != libc::DT_UNKNOWN {
                    match &*name_str {
                        "." | ".." | "dir" => assert_eq!(type_, libc::DT_DIR),
                        "file.txt" => assert_eq!(type_, libc::DT_REG),
                        "link1" | "link2" => assert_eq!(type_, libc::DT_LNK),
                        _ => panic!("unexpected filename {name_str:?}"),
                    }
                }
            }

            entries.push(name_str.into_owned());
        }
        errno_check(libc::closedir(dirp));
        entries.sort();
        assert_eq!(&entries, &[".", "..", "dir", "file.txt", "link1", "link2"]);
    }

    fs::remove_dir_all(&dir_path).unwrap();
}

fn test_dirfd() {
    let path = utils::prepare("miri_test_libc_opendir_closedir");
    fs::create_dir(&path).expect("create_dir failed");
    let cpath = utils::into_c_string(path);
    let dir: *mut libc::DIR = unsafe { libc::opendir(cpath.as_ptr()) };
    assert!(!dir.is_null());

    let dirfd = unsafe { libc::dirfd(dir) };
    let dirfd2 = unsafe { libc::dirfd(dir) };
    assert_eq!(dirfd, dirfd2); // make sure we always return the same one

    let mut stat = MaybeUninit::<libc::stat>::uninit();
    errno_check(unsafe { libc::fstat(dirfd, stat.as_mut_ptr()) });
    let stat = unsafe { stat.assume_init_ref() };

    assert_eq!(stat.st_mode & libc::S_IFMT, libc::S_IFDIR);
    assert_ne!(stat.st_mode & libc::S_IRUSR, 0, "owner should be able to read");

    // Check that all fields are initialized.
    check_stat_fields(stat);

    // We can also call fstatat on this.
    let mut stat = MaybeUninit::<libc::stat>::uninit();
    let err =
        errno_result(unsafe { libc::fstatat(dirfd, c"missing".as_ptr(), stat.as_mut_ptr(), 0) })
            .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT);
    errno_check(unsafe { libc::fstatat(dirfd, c".".as_ptr(), stat.as_mut_ptr(), 0) });
    let stat = unsafe { stat.assume_init_ref() };
    assert_eq!(stat.st_mode & libc::S_IFMT, libc::S_IFDIR);
    assert_ne!(stat.st_mode & libc::S_IRUSR, 0, "owner should be able to read");
    check_stat_fields(stat);

    // Close the stream.
    errno_check(unsafe { libc::closedir(dir) });

    // `closedir` should also have closed the underlying FD.
    let err = errno_result(unsafe { libc::close(dirfd) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EBADF);
}

/// Check that all common fields of a `stat` struct are initialized.
pub fn check_stat_fields(stat: &libc::stat) {
    let _st_size = stat.st_size;
    let _st_mode = stat.st_mode;
    let _st_nlink = stat.st_nlink;
    let _st_blksize = stat.st_blksize;
    let _st_blocks = stat.st_blocks;
    let _st_ino = stat.st_ino;
    let _st_dev = stat.st_dev;
    let _st_uid = stat.st_uid;
    let _st_gid = stat.st_gid;
    let _st_rdev = stat.st_rdev;
    let _st_atime = stat.st_atime;
    let _st_mtime = stat.st_mtime;
    let _st_ctime = stat.st_ctime;
    let _st_atime_nsec = stat.st_atime_nsec;
    let _st_mtime_nsec = stat.st_mtime_nsec;
    let _st_ctime_nsec = stat.st_ctime_nsec;
}

/// Test reading with an offset.
fn test_pread<T: From<i32>>(
    pread: unsafe extern "C" fn(
        fd: libc::c_int,
        buf: *mut libc::c_void,
        count: libc::size_t,
        offset: T,
    ) -> libc::ssize_t,
) {
    let file_contents = [1u8, 2, 3, 4, 5, 6];
    let path = utils::prepare_with_content("miri-pass-libc-pread.txt", &file_contents);
    let cpath = utils::into_c_string(path);
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) }).unwrap();

    let mut buffer = [0u8; 2];

    // Read with a 2 byte offset.
    const OFFSET: usize = 2;
    let bytes_read = unsafe {
        errno_result(pread(
            fd,
            buffer.as_mut_ptr().cast(),
            buffer.len() as libc::size_t,
            T::from(OFFSET as i32),
        ))
        .unwrap() as usize
    };

    // We should read at least one byte.
    assert!(bytes_read > 0);
    // The read should start at the provided byte offset.
    assert_eq!(&buffer[0..bytes_read], &file_contents[OFFSET..(bytes_read + OFFSET)]);

    // This should not affect the file position.
    let data = libc_utils::read_to_end(fd).unwrap();
    assert_eq!(data, file_contents);

    // Negative offset errors with EINVAL.
    let err = unsafe {
        errno_result(pread(
            fd,
            buffer.as_mut_ptr().cast(),
            buffer.len() as libc::size_t,
            T::from(-1),
        ))
        .unwrap_err()
    };
    assert_eq!(err.raw_os_error().unwrap(), libc::EINVAL);
}

/// Test vectored reads with multiple buffers.
fn test_readv() {
    let file_contents = [1u8, 2, 3, 4, 5, 6];
    let path = utils::prepare_with_content("miri-pass-libc-readv.txt", &file_contents);
    let cpath = utils::into_c_string(path);
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) }).unwrap();

    let mut buffer = [0u8; 4];
    let (buffer1, buffer2) = buffer.split_at_mut(2);

    let iov = [
        libc::iovec { iov_base: ptr::null_mut::<libc::c_void>(), iov_len: 0 as libc::size_t },
        libc::iovec {
            iov_base: buffer1.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: buffer1.len() as libc::size_t,
        },
        libc::iovec {
            iov_base: buffer2.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: buffer2.len() as libc::size_t,
        },
    ];

    let bytes_read = unsafe {
        errno_result(libc::readv(fd, iov.as_ptr(), iov.len() as libc::c_int)).unwrap() as usize
    };

    // The vectored read should read at least one byte.
    assert!(bytes_read > 0);
    assert_eq!(&buffer[0..bytes_read], &file_contents[0..bytes_read]);

    // A negative `iovcnt` is invalid.
    let err = errno_result(unsafe { libc::readv(fd, iov.as_ptr(), -1) }).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EINVAL));

    // The total length of the buffers must fit in `ssize_t`.
    // Since we do a deref check in `readv`, we can only really test this on 32bit targets.
    // Also 32bit Linux on 64bit hosts does not seem to check this either, so we only check in Miri.
    if cfg!(miri) && cfg!(target_pointer_width = "32") {
        const CHUNKS: usize = 32;
        let mut buffer = vec![0u8; (isize::MAX as usize) / CHUNKS];
        let mut iov = vec![];
        for _ in 0..=CHUNKS {
            // add buffer CHUNKS+1 times
            iov.push(libc::iovec {
                iov_base: buffer.as_mut_ptr().cast::<libc::c_void>(),
                iov_len: buffer.len() as libc::size_t,
            });
        }
        let err = errno_result(unsafe { libc::readv(fd, iov.as_ptr(), iov.len() as libc::c_int) })
            .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
    }
}

/// Test that vectored reads without any buffers return zero.
fn test_readv_empty_bufs() {
    if cfg!(all(not(miri), target_vendor = "apple")) {
        // native macOS returns an error here :shrug:
        return;
    }

    let path = utils::prepare_with_content("miri-pass-libc-readv-empty-bufs.txt", &[1u8, 2, 3]);
    let cpath = utils::into_c_string(path);
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) }).unwrap();
    unsafe { assert_eq!(errno_result(libc::readv(fd, ptr::null::<libc::iovec>(), 0)).unwrap(), 0) };
}

/// Test vectored reads with multiple buffers and a byte offset.
///
/// **Note**: We skip this test on Solaris targets because Solaris
/// doesn't have `preadv`.
#[cfg(not(target_os = "solaris"))]
fn test_preadv() {
    let file_contents = [1u8, 2, 3, 4, 5, 6];
    let path = utils::prepare_with_content("miri-pass-libc-preadv.txt", &file_contents);
    let cpath = utils::into_c_string(path);
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) }).unwrap();

    let mut buffer = [0u8; 4];
    let (buffer1, buffer2) = buffer.split_at_mut(2);

    let iov = [
        libc::iovec { iov_base: ptr::null_mut::<libc::c_void>(), iov_len: 0 as libc::size_t },
        libc::iovec {
            iov_base: buffer1.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: buffer1.len() as libc::size_t,
        },
        libc::iovec {
            iov_base: buffer2.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: buffer2.len() as libc::size_t,
        },
    ];

    // Read with a 2 byte offset.
    const OFFSET: usize = 2;
    let bytes_read = unsafe {
        errno_result(libc::preadv(
            fd,
            iov.as_ptr(),
            iov.len() as libc::c_int,
            OFFSET as libc::off_t,
        ))
        .unwrap() as usize
    };

    // The vectored read should read at least one byte.
    assert!(bytes_read > 0);
    // The vectored read should start at the provided byte offset.
    assert_eq!(&buffer[0..bytes_read], &file_contents[OFFSET..(bytes_read + OFFSET)]);
}

/// Test writing with an offset.
fn test_pwrite<T: From<i32>>(
    pwrite: unsafe extern "C" fn(
        fd: libc::c_int,
        buf: *const libc::c_void,
        count: libc::size_t,
        offset: T,
    ) -> libc::ssize_t,
) {
    let path = utils::prepare_with_content("miri-pass-libc-pwritev.txt", &[]);
    let cpath = utils::into_c_string(path);
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_WRONLY) }).unwrap();

    let write_buffer = [1u8, 2, 3, 4, 5, 6];

    // Write with a 2 byte offset.
    const OFFSET: usize = 2;
    let bytes_written = unsafe {
        errno_result(pwrite(
            fd,
            write_buffer.as_ptr().cast(),
            write_buffer.len() as libc::size_t,
            T::from(OFFSET as i32),
        ))
        .unwrap() as usize
    };
    // We should write at least one byte.
    assert!(bytes_written > 0);

    // This does not affect the position.
    let pos = errno_result(unsafe { libc::lseek(fd, 0, libc::SEEK_CUR) }).unwrap();
    assert_eq!(pos, 0);

    // Negative offset fails wieth EINVAL.
    let err = unsafe {
        errno_result(pwrite(
            fd,
            write_buffer.as_ptr().cast(),
            write_buffer.len() as libc::size_t,
            T::from(-1),
        ))
        .unwrap_err()
    };
    assert_eq!(err.raw_os_error().unwrap(), libc::EINVAL);

    // Check that the write worked correctly.
    // Open the FD again in readonly mode and with an unadvanced pointer.
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) }).unwrap();

    let mut read_buffer = [0u8; 16];
    // Read offset + bytes written.
    unsafe {
        libc_utils::read_exact_generic(
            read_buffer.as_mut_ptr().cast(),
            (bytes_written + OFFSET) as libc::size_t,
            libc_utils::Retry::NoRetry,
            |buf, count| libc::read(fd, buf, count),
        )
        .unwrap()
    };

    // The write should start at the provided byte offset.
    assert_eq!(&write_buffer[0..bytes_written], &read_buffer[OFFSET..(bytes_written + OFFSET)]);
}

/// Test vectored writes with multiple buffers.
fn test_writev() {
    let path = utils::prepare_with_content("miri-pass-libc-writev.txt", &[]);
    let cpath = utils::into_c_string(path);
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_WRONLY) }).unwrap();

    let mut write_buffer = [1u8, 2, 3, 4, 5, 6];
    let (buffer1, buffer2) = write_buffer.split_at_mut(3);

    let iov = [
        libc::iovec { iov_base: ptr::null_mut::<libc::c_void>(), iov_len: 0 as libc::size_t },
        libc::iovec {
            iov_base: buffer1.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: buffer1.len() as libc::size_t,
        },
        libc::iovec {
            iov_base: buffer2.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: buffer2.len() as libc::size_t,
        },
    ];

    let bytes_written = unsafe {
        errno_result(libc::writev(fd, iov.as_ptr(), iov.len() as libc::c_int)).unwrap() as usize
    };
    // The vectored write should write at least one byte.
    assert!(bytes_written > 0);

    // A negative `iovcnt` is invalid.
    let err = errno_result(unsafe { libc::writev(fd, iov.as_ptr(), -1) }).unwrap_err();
    assert_eq!(err.raw_os_error(), Some(libc::EINVAL));

    // The total length of the buffers must fit in `ssize_t`.
    // Also 32bit Linux on 64bit hosts does not seem to check this either, so we only check in Miri.
    if cfg!(miri) && cfg!(target_pointer_width = "32") {
        const CHUNKS: usize = 32;
        let mut buffer = vec![0u8; (isize::MAX as usize) / CHUNKS];
        let mut iov = vec![];
        for _ in 0..=CHUNKS {
            // add buffer CHUNKS+1 times
            iov.push(libc::iovec {
                iov_base: buffer.as_mut_ptr().cast::<libc::c_void>(),
                iov_len: buffer.len() as libc::size_t,
            });
        }
        let err = errno_result(unsafe { libc::writev(fd, iov.as_ptr(), iov.len() as libc::c_int) })
            .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
    }

    // The failed writes must not have written anything.
    let pos = errno_result(unsafe { libc::lseek(fd, 0, libc::SEEK_CUR) }).unwrap();
    assert_eq!(pos as usize, bytes_written);

    // Open the FD again in readonly mode and with an unadvanced pointer.
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) }).unwrap();

    let mut read_buffer = [0u8; 16];
    unsafe {
        libc_utils::read_exact_generic(
            read_buffer.as_mut_ptr().cast(),
            bytes_written as libc::size_t,
            libc_utils::Retry::NoRetry,
            |buf, count| libc::read(fd, buf, count),
        )
        .unwrap()
    };

    assert_eq!(&write_buffer[0..bytes_written], &read_buffer[0..bytes_written]);
}

/// Test that vectored writes without any buffers return zero.
fn test_writev_empty_bufs() {
    if cfg!(all(not(miri), target_vendor = "apple")) {
        // native macOS returns an error here :shrug:
        return;
    }

    let path = utils::prepare_with_content("miri-pass-libc-writev-empty-bufs.txt", &[1u8, 2, 3]);
    let cpath = utils::into_c_string(path);
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_WRONLY) }).unwrap();
    unsafe {
        assert_eq!(errno_result(libc::writev(fd, ptr::null::<libc::iovec>(), 0)).unwrap(), 0)
    };
}

/// Test vectored writes with multiple buffers and a byte offset.
///
/// **Note**: We skip this test on Solaris targets because Solaris
/// doesn't have `pwritev`.
#[cfg(not(target_os = "solaris"))]
fn test_pwritev() {
    let path = utils::prepare_with_content("miri-pass-libc-pwritev.txt", &[]);
    let cpath = utils::into_c_string(path);
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_WRONLY) }).unwrap();

    let mut write_buffer = [1u8, 2, 3, 4, 5, 6];
    let (buffer1, buffer2) = write_buffer.split_at_mut(3);

    let iov = [
        libc::iovec { iov_base: ptr::null_mut::<libc::c_void>(), iov_len: 0 as libc::size_t },
        libc::iovec {
            iov_base: buffer1.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: buffer1.len() as libc::size_t,
        },
        libc::iovec {
            iov_base: buffer2.as_mut_ptr().cast::<libc::c_void>(),
            iov_len: buffer2.len() as libc::size_t,
        },
    ];

    // Write with a 2 byte offset.
    const OFFSET: usize = 2;
    let bytes_written = unsafe {
        errno_result(libc::pwritev(
            fd,
            iov.as_ptr(),
            iov.len() as libc::c_int,
            OFFSET as libc::off_t,
        ))
        .unwrap() as usize
    };
    // The vectored write should write at least one byte.
    assert!(bytes_written > 0);

    // Open the FD again in readonly mode and with an unadvanced pointer.
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) }).unwrap();

    let mut read_buffer = [0u8; 16];
    // Read offset + bytes written.
    unsafe {
        libc_utils::read_exact_generic(
            read_buffer.as_mut_ptr().cast(),
            (bytes_written + OFFSET) as libc::size_t,
            libc_utils::Retry::NoRetry,
            |buf, count| libc::read(fd, buf, count),
        )
        .unwrap()
    };

    // The vectored write should start at the provided byte offset.
    assert_eq!(&write_buffer[0..bytes_written], &read_buffer[OFFSET..(bytes_written + OFFSET)]);
}

/// Test repositioning the file offset.
fn test_lseek<T: From<i32> + From<i8> + Ord + std::fmt::Debug>(
    lseek: unsafe extern "C" fn(fd: libc::c_int, offset: T, whence: libc::c_int) -> T,
) {
    let file_contents = [1u8, 2, 3, 4, 5, 6];
    let path = utils::prepare_with_content("miri-pass-libc-lseek.txt", &file_contents);
    let cpath = utils::into_c_string(path);
    let fd = errno_result(unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY) }).unwrap();

    // To make SEEK_SET and SEEK_CUR behave differently, read a byte to advance the position to 1.
    assert_eq!(libc_utils::read_exact_array::<1>(fd).unwrap(), [file_contents[0]]);

    // SEEK_SET: Offset relative to the start of the file.
    assert_eq!(
        errno_result(unsafe { lseek(fd, T::from(2i32), libc::SEEK_SET) }).unwrap(),
        T::from(2i32)
    );

    assert_eq!(libc_utils::read_exact_array::<1>(fd).unwrap(), [file_contents[2]]);

    // SEEK_CUR: Offset relative to the current position.
    // The previous read advanced the current position to 3.
    assert_eq!(
        errno_result(unsafe { lseek(fd, T::from(1i32), libc::SEEK_CUR) }).unwrap(),
        T::from(4i32)
    );

    assert_eq!(libc_utils::read_exact_array::<1>(fd).unwrap(), [file_contents[4]]);

    // SEEK_END: Offset relative to the end of the file.
    assert_eq!(
        errno_result(unsafe { lseek(fd, T::from(-2i32), libc::SEEK_END) }).unwrap(),
        T::from(4i32)
    );

    assert_eq!(libc_utils::read_exact_array::<1>(fd).unwrap(), [file_contents[4]]);

    // invalid fd
    let err = errno_result(unsafe { lseek(-1, T::from(2i32), libc::SEEK_SET) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EBADF);

    // negative offset + SEEK_SET
    let err = errno_result(unsafe { lseek(fd, T::from(-1i32), libc::SEEK_SET) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EINVAL);

    // invalid whence
    let err = errno_result(unsafe { lseek(fd, T::from(2i32), 99) }).unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::EINVAL);
}

fn test_readlink() {
    if !utils::have_symlink_permission() {
        return;
    }

    let bytes = b"Hello, World!\n";
    let path = utils::prepare_with_content("miri_test_fs_link_target.txt", bytes);
    let expected_path = path.as_os_str().as_bytes();

    let symlink_path = utils::prepare("miri_test_fs_symlink.txt");
    fs::symlink(&path, &symlink_path).unwrap();

    // Test that the expected string gets written to a buffer of proper
    // length, and that a trailing null byte is not written.
    let symlink_c_str = utils::into_c_string(symlink_path);
    let symlink_c_ptr = symlink_c_str.as_ptr();

    // Make the buf one byte larger than it needs to be,
    // and check that the last byte is not overwritten.
    let mut large_buf = vec![0xFF; expected_path.len() + 1];
    let res = errno_result(unsafe {
        libc::readlink(symlink_c_ptr, large_buf.as_mut_ptr().cast(), large_buf.len())
    })
    .unwrap();
    // Check that the resolved path was properly written into the buf.
    assert_eq!(&large_buf[..(large_buf.len() - 1)], expected_path);
    assert_eq!(large_buf.last(), Some(&0xFF));
    assert_eq!(res, (large_buf.len() - 1) as isize);

    // Test that the resolved path is truncated if the provided buffer
    // is too small.
    let mut small_buf = [0u8; 2];
    let res = errno_result(unsafe {
        libc::readlink(symlink_c_ptr, small_buf.as_mut_ptr().cast(), small_buf.len())
    })
    .unwrap();
    assert_eq!(small_buf, &expected_path[..small_buf.len()]);
    assert_eq!(res, small_buf.len() as isize);

    // Test that we report a proper error for a missing path.
    let err = errno_result(unsafe {
        libc::readlink(
            c"MIRI_MISSING_FILE_NAME".as_ptr(),
            small_buf.as_mut_ptr().cast(),
            small_buf.len(),
        )
    })
    .unwrap_err();
    assert_eq!(err.raw_os_error().unwrap(), libc::ENOENT);
}

fn test_linkat() {
    let source = utils::prepare_with_content("miri_test_libc_linkat_source.txt", b"hello");
    let link = utils::prepare("miri_test_libc_linkat_link.txt");

    let c_source = utils::into_c_string(&source);
    let c_link = utils::into_c_string(&link);

    // Call linkat
    unsafe {
        errno_check(libc::linkat(
            libc::AT_FDCWD,
            c_source.as_ptr(),
            libc::AT_FDCWD,
            c_link.as_ptr(),
            0,
        ));
    }

    // Verify that the hard link works:
    // Modifications to one are visible through the other.
    fs::write(&source, b"hello world").unwrap();
    let contents = fs::read(&link).unwrap();
    assert_eq!(contents, b"hello world");

    // Verify null ptr behavior.
    errno_check_err!(
        unsafe { libc::linkat(libc::AT_FDCWD, ptr::null(), libc::AT_FDCWD, c_link.as_ptr(), 0) },
        libc::EFAULT
    );
    errno_check_err!(
        unsafe { libc::linkat(libc::AT_FDCWD, c_source.as_ptr(), libc::AT_FDCWD, ptr::null(), 0) },
        libc::EFAULT
    );

    // Cleanup
    fs::remove_file(&source).unwrap();
    fs::remove_file(&link).unwrap();
}

fn test_short_fs_operations() {
    if !cfg!(miri) {
        // This test is not expected to work natively.
        return;
    }

    let path = utils::prepare_with_content("miri_test_libc_short_fs_ops.txt", &[0u8; 100]);

    let file = fs::OpenOptions::new().read(true).write(true).open(&path).unwrap();
    let mut buf = [0u8; 32];

    // Ensure we sometimes do incomplete writes.
    utils::check_nondet(|| unsafe {
        errno_check(libc::lseek(file.as_raw_fd(), 0, libc::SEEK_SET));
        let num =
            errno_result(libc::write(file.as_raw_fd(), buf.as_ptr().cast(), buf.len())).unwrap();
        num as usize == buf.len()
    });
    utils::check_nondet(|| unsafe {
        let num = errno_result(libc::pwrite(file.as_raw_fd(), buf.as_ptr().cast(), buf.len(), 0))
            .unwrap();
        num as usize == buf.len()
    });
    utils::check_nondet(|| unsafe {
        errno_check(libc::lseek(file.as_raw_fd(), 0, libc::SEEK_SET));
        let iov = [libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: buf.len() }];
        let num =
            errno_result(libc::writev(file.as_raw_fd(), iov.as_ptr(), iov.len() as i32)).unwrap();
        num as usize == buf.len()
    });
    #[cfg(not(target_os = "solaris"))]
    utils::check_nondet(|| unsafe {
        let iov = [libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: buf.len() }];
        let num = errno_result(libc::pwritev(file.as_raw_fd(), iov.as_ptr(), iov.len() as i32, 0))
            .unwrap();
        num as usize == buf.len()
    });
    // Ensure we sometimes do incomplete reads.
    utils::check_nondet(|| unsafe {
        errno_check(libc::lseek(file.as_raw_fd(), 0, libc::SEEK_SET));
        let num =
            errno_result(libc::read(file.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len())).unwrap();
        num as usize == buf.len()
    });
    utils::check_nondet(|| unsafe {
        let num =
            errno_result(libc::pread(file.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len(), 0))
                .unwrap();
        num as usize == buf.len()
    });
    utils::check_nondet(|| unsafe {
        errno_check(libc::lseek(file.as_raw_fd(), 0, libc::SEEK_SET));
        let iov = [libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: buf.len() }];
        let num =
            errno_result(libc::readv(file.as_raw_fd(), iov.as_ptr(), iov.len() as i32)).unwrap();
        num as usize == buf.len()
    });
    #[cfg(not(target_os = "solaris"))]
    utils::check_nondet(|| unsafe {
        let iov = [libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: buf.len() }];
        let num = errno_result(libc::preadv(file.as_raw_fd(), iov.as_ptr(), iov.len() as i32, 0))
            .unwrap();
        num as usize == buf.len()
    });

    #[cfg(target_os = "linux")]
    {
        // copy_file_range can also go short.
        let path2 = utils::prepare_with_content("miri_test_libc_short_fs_ops2.txt", &[]);
        let file2 = fs::OpenOptions::new().write(true).open(&path2).unwrap();
        utils::check_nondet(|| unsafe {
            errno_check(libc::lseek(file.as_raw_fd(), 0, libc::SEEK_SET));
            let len = 32;
            let num = errno_result(libc::copy_file_range(
                file.as_raw_fd(),
                ptr::null_mut(),
                file2.as_raw_fd(),
                ptr::null_mut(),
                len,
                /* flags */ 0,
            ))
            .unwrap();
            num as usize == len
        });
        fs::remove_file(&path2).unwrap();
    }

    // Clean up
    fs::remove_file(&path).unwrap();
}
