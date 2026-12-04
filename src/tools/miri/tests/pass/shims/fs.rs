//@compile-flags: -Zmiri-disable-isolation
//@run-native

#![feature(io_error_more)]
#![feature(io_error_uncategorized)]
#![feature(dirfd)]
#![feature(rename_noreplace)]
#![feature(seek_stream_len)]
#![feature(set_permissions_nofollow)]
#![feature(is_ok_err_or)]
#![cfg_attr(unix, feature(unix_file_vectored_at))]
#![allow(unused_features)] // feature use depends on target

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::{
    self, File, OpenOptions, create_dir, read_dir, remove_dir, remove_dir_all, remove_file, rename,
};
use std::io::{
    Error, ErrorKind, IoSlice, IoSliceMut, IsTerminal, Read, Result, Seek, SeekFrom, Write,
};
use std::path::{Path, PathBuf};

#[rustfmt::skip]
#[cfg(unix)]
use std::os::unix::fs::{symlink as symlink_file, symlink as symlink_dir};
#[cfg(windows)]
use std::os::windows::fs::{symlink_dir, symlink_file};

#[path = "../../utils/mod.rs"]
mod utils;

fn main() {
    test_path_conversion();
    test_file();
    test_file_create_new();
    test_metadata();
    test_seek();
    test_errors();
    test_from_raw_os_error();
    test_file_clone();
    test_file_set_len();
    test_file_sync();
    test_rename();
    // Miri supports rename_noreplace on Linux and Android targets.
    if cfg!(any(target_os = "linux", target_os = "android", not(miri))) {
        test_rename_noreplace();
    }
    // Only these targets lower `set_times` to `futimens`/`utimensat` (macOS/Windows differ).
    if cfg!(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "solaris",
        target_os = "illumos",
        not(miri)
    )) {
        test_file_set_times();
        test_set_times();
        test_set_times_nofollow();
    }
    // Windows file handling is very incomplete.
    if cfg!(not(windows)) || cfg!(not(miri)) {
        test_append();
        test_fs_set_permissions();
        test_set_permissions_nofollow();
        test_file_set_permissions();

        test_create_new_dangling_symlink();
        test_directory();
        test_canonicalize();
        #[cfg(not(target_os = "solaris"))] // does not have flock
        test_flock();
        test_symlink();
        test_hard_link();
        // Uses different shims on apple that we do not support.
        if cfg!(not(all(miri, target_vendor = "apple"))) {
            test_copy();
        }

        test_readv_writev();
        #[cfg(unix)]
        test_pread_pwrite();
        #[cfg(all(unix, not(target_os = "solaris")))]
        test_preadv_pwritev();

        test_directory_handle();
    }
}

fn test_path_conversion() {
    let tmp = utils::tmp();
    assert!(tmp.is_absolute(), "{:?} is not absolute", tmp);
    assert!(tmp.is_dir(), "{:?} is not a directory", tmp);
}

fn test_file() {
    let bytes = b"Hello, World!\n";
    let path = utils::prepare("miri_test_fs_file.txt");

    // Test creating, writing and closing a file (closing is tested when `file` is dropped).
    let mut file = File::create(&path).unwrap();
    let _dbg = format!("{file:?}"); // ensure we have the shims for this
    assert!(!file.metadata().unwrap().permissions().readonly()); // new file shouldn't be read-only
    // Writing 0 bytes should not change the file contents.
    file.write(&mut []).unwrap();
    assert_eq!(file.metadata().unwrap().len(), 0);

    file.write_all(bytes).unwrap();
    assert_eq!(file.metadata().unwrap().len(), bytes.len() as u64);
    // Test opening, reading and closing a file.
    let mut file = File::open(&path).unwrap();
    let mut contents = Vec::new();
    // Reading 0 bytes should not move the file pointer.
    file.read(&mut []).unwrap();
    // Reading until EOF should get the whole text.
    file.read_to_end(&mut contents).unwrap();
    assert_eq!(bytes, contents.as_slice());

    assert!(!file.is_terminal());

    // Writing to a file opened for reading should error (and not stop interpretation). This
    // produces EBADF on Unix but std does not categorize the error so we don't check for details.
    let err = file.write(&[0]).unwrap_err();
    if cfg!(windows) {
        assert_eq!(err.kind(), ErrorKind::PermissionDenied);
    }
    // However, writing 0 bytes can succeed or fail.
    let _ignore = file.write(&[]);

    // Test calling File::create on an existing file, since that uses a different code path
    File::create(&path).unwrap();

    // Removing file should succeed.
    remove_file(&path).unwrap();

    // Opening a directory as a file has target-specific behavior.
    let res = File::open(&path.parent().unwrap());
    if cfg!(unix) {
        // On Unix this just works.
        let mut file = res.unwrap();
        // But reading errors.
        let err = file.read(&mut [0u8; 32]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::IsADirectory);
    } else {
        // On Windows, it errors.
        assert_eq!(res.unwrap_err().kind(), ErrorKind::PermissionDenied);
    }
    // Opening for writing has a target-specific error.
    let err = OpenOptions::new().write(true).open(&path.parent().unwrap()).unwrap_err();
    if cfg!(unix) {
        assert_eq!(err.kind(), ErrorKind::IsADirectory);
    } else {
        assert_eq!(err.kind(), ErrorKind::PermissionDenied);
    }

    // We can get a file for stderr/stdout (but not on Windows).
    cfg_select! {
        unix => {
            use std::os::fd::AsFd;

            let fd = std::io::stdout().as_fd().try_clone_to_owned().unwrap();
            let mut f = std::fs::File::from(fd);
            f.metadata().unwrap();
            writeln!(f, "hello stdout").unwrap();

            let fd = std::io::stderr().as_fd().try_clone_to_owned().unwrap();
            let mut f = std::fs::File::from(fd);
            f.metadata().unwrap();
            writeln!(f, "hello stderr").unwrap();
        }
        _ => {
            // keep the output consistent.
            println!("hello stdout");
            eprintln!("hello stderr");
        }
    }
}

fn test_file_clone() {
    let bytes = b"Hello, World!\n";
    let path = utils::prepare_with_content("miri_test_fs_file_clone.txt", bytes);

    // Cloning a file should be successful.
    let file = File::open(&path).unwrap();
    let mut cloned = file.try_clone().unwrap();
    // Reading from a cloned file should get the same text.
    let mut contents = Vec::new();
    cloned.read_to_end(&mut contents).unwrap();
    assert_eq!(bytes, contents.as_slice());

    // Removing file should succeed.
    remove_file(&path).unwrap();
}

fn test_file_create_new() {
    let path = utils::prepare("miri_test_fs_file_create_new.txt");

    // Creating a new file that doesn't yet exist should succeed.
    OpenOptions::new().write(true).create_new(true).open(&path).unwrap();
    // Creating a new file that already exists should fail.
    let err = OpenOptions::new().write(true).create_new(true).open(&path).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::AlreadyExists);
    // Optionally creating a new file that already exists should succeed.
    OpenOptions::new().write(true).create(true).open(&path).unwrap();

    // Clean up
    remove_file(&path).unwrap();
}

// Merge this into the test above once it works on Windows.
fn test_create_new_dangling_symlink() {
    if !utils::have_symlink_permission() {
        return;
    }

    let path = utils::prepare("miri_test_fs_file_create_new_dangling_symlink.txt");
    // Create dangling symlink
    symlink_file("does-not-exist", &path).unwrap();
    // That's enough to make `create_new` fail.
    let err = OpenOptions::new().write(true).create_new(true).open(&path).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::AlreadyExists);
}

fn test_seek() {
    let bytes = b"Hello, entire World!\n";
    let path = utils::prepare_with_content("miri_test_fs_seek.txt", bytes);

    let mut file = File::open(&path).unwrap();
    let mut contents = Vec::new();
    assert_eq!(file.stream_position().unwrap(), 0);
    if cfg!(not(windows)) {
        // FIXME: stream_len not supported on Windows
        assert_eq!(file.stream_len().unwrap(), bytes.len() as u64);
    }
    file.read_to_end(&mut contents).unwrap();
    assert_eq!(bytes, contents.as_slice());
    assert_eq!(file.stream_position().unwrap(), bytes.len() as u64);
    // Test that seeking to the beginning and reading until EOF gets the text again.
    file.seek(SeekFrom::Start(0)).unwrap();
    assert_eq!(file.stream_position().unwrap(), 0);
    let mut contents = Vec::new();
    file.read_to_end(&mut contents).unwrap();
    assert_eq!(bytes, contents.as_slice());
    // Test seeking relative to the end of the file.
    file.seek(SeekFrom::End(-1)).unwrap();
    assert_eq!(file.stream_position().unwrap(), bytes.len().strict_sub(1) as u64);
    let mut contents = Vec::new();
    file.read_to_end(&mut contents).unwrap();
    assert_eq!(&bytes[bytes.len() - 1..], contents.as_slice());
    // Test seeking relative to the current position.
    file.seek(SeekFrom::Start(5)).unwrap();
    file.seek(SeekFrom::Current(-3)).unwrap();
    assert_eq!(file.stream_position().unwrap(), 2);
    let mut contents = Vec::new();
    file.read_to_end(&mut contents).unwrap();
    assert_eq!(&bytes[2..], contents.as_slice());

    // Removing file should succeed.
    remove_file(&path).unwrap();
}

fn test_append() {
    let bytes = b"Hello";
    let path = utils::prepare_with_content("miri_test_fs_append.txt", bytes);

    let mut file = OpenOptions::new().append(true).open(&path).unwrap();
    file.write_all(b" World").unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    file.write_all(b"!\n").unwrap();
    drop(file);
    assert_eq!(fs::read(&path).unwrap(), b"Hello World!\n");

    // Also try combining this with reading.
    let mut file = OpenOptions::new().read(true).append(true).open(&path).unwrap();
    let mut buf = [0u8; 2];
    file.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"He");
    file.write_all(b"Next?").unwrap();
    file.seek(SeekFrom::Current(-6)).unwrap();
    file.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"\nN");
    drop(file);

    remove_file(&path).unwrap();
}

fn check_metadata(bytes: &[u8], path: &Path) -> Result<()> {
    // Test that the file metadata is correct.
    let metadata = path.metadata()?;
    // `path` should point to a file.
    assert!(metadata.is_file());
    // The size of the file must be equal to the number of written bytes.
    assert_eq!(bytes.len() as u64, metadata.len());
    Ok(())
}

fn test_metadata() {
    let bytes = b"Hello, meta-World!\n";
    let path = utils::prepare_with_content("miri_test_fs_metadata.txt", bytes);

    // Test that metadata of an absolute path is correct.
    check_metadata(bytes, &path).expect("absolute path metadata");
    // Test that metadata of a relative path is correct.
    std::env::set_current_dir(path.parent().unwrap()).unwrap();
    check_metadata(bytes, Path::new(path.file_name().unwrap())).expect("relative path metadata");

    assert!(path.exists());
    assert!(path.try_exists().unwrap());
    assert!(path.is_file());
    assert!(!path.is_dir());

    // Removing file should succeed.
    remove_file(&path).unwrap();
}

fn test_file_set_len() {
    let bytes = b"Hello, World!\n";
    let path = utils::prepare_with_content("miri_test_fs_set_len.txt", bytes);

    // Test extending the file
    let mut file = OpenOptions::new().read(true).write(true).open(&path).unwrap();
    let bytes_extended = b"Hello, World!\n\x00\x00\x00\x00\x00\x00";
    file.set_len(20).unwrap();
    let mut contents = Vec::new();
    file.read_to_end(&mut contents).unwrap();
    assert_eq!(bytes_extended, contents.as_slice());

    // Test truncating the file
    file.seek(SeekFrom::Start(0)).unwrap();
    file.set_len(10).unwrap();
    let mut contents = Vec::new();
    file.read_to_end(&mut contents).unwrap();
    assert_eq!(&bytes[..10], contents.as_slice());

    // Can't use set_len on a file not opened for writing
    let file = OpenOptions::new().read(true).open(&path).unwrap();
    // Due to https://github.com/rust-lang/miri/issues/4457, we have to assume the failure could
    // be either of the Windows or Unix kind, no matter which platform we're on.
    let err = file.set_len(14).unwrap_err();
    assert!(
        [ErrorKind::PermissionDenied, ErrorKind::InvalidInput].contains(&err.kind()),
        "unexpected error: {err}"
    );

    remove_file(&path).unwrap();
}

fn test_file_sync() {
    let bytes = b"Hello, World!\n";
    let path = utils::prepare_with_content("miri_test_fs_sync.txt", bytes);

    // Test that we can call sync_data and sync_all (can't readily test effects of this operation)
    let file = OpenOptions::new().write(true).open(&path).unwrap();
    file.sync_data().unwrap();
    file.sync_all().unwrap();

    // Test that we can call sync_data and sync_all on a file opened for reading on unix, but not
    // on Windows
    let file = File::open(&path).unwrap();
    if cfg!(unix) {
        file.sync_data().unwrap();
        file.sync_all().unwrap();
    } else {
        file.sync_data().unwrap_err();
        file.sync_all().unwrap_err();
    }

    remove_file(&path).unwrap();
}

fn test_file_set_times() {
    use std::fs::FileTimes;
    use std::time::{Duration, SystemTime};

    let path = utils::prepare_with_content("miri_test_fs_set_times.txt", b"hello");
    let file = OpenOptions::new().write(true).open(&path).unwrap();

    // Use fixed, whole-second timestamps to avoid sub-second granularity differences between
    // file systems.
    let accessed = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let modified = SystemTime::UNIX_EPOCH + Duration::from_secs(1_234_567_890);

    // Setting both timestamps round-trips through the file's metadata.
    file.set_times(FileTimes::new().set_accessed(accessed).set_modified(modified)).unwrap();
    let metadata = file.metadata().unwrap();
    assert_eq!(metadata.accessed().unwrap(), accessed);
    assert_eq!(metadata.modified().unwrap(), modified);

    // Setting only the modification time (`UTIME_OMIT` for access) leaves the access time alone.
    let newer_modified = SystemTime::UNIX_EPOCH + Duration::from_secs(2_000_000_000);
    file.set_times(FileTimes::new().set_modified(newer_modified)).unwrap();
    let metadata = file.metadata().unwrap();
    assert_eq!(metadata.accessed().unwrap(), accessed);
    assert_eq!(metadata.modified().unwrap(), newer_modified);

    // 32-bit FreeBSD cannot represent timestamps beyond 2038.
    if !cfg!(all(target_os = "freebsd", target_pointer_width = "32")) {
        // On 32-bit glibc, std needs the weak `__futimens64` symbol for dates past 2038.
        let future_modified = SystemTime::UNIX_EPOCH + Duration::from_secs(3_000_000_000);
        file.set_times(FileTimes::new().set_modified(future_modified)).unwrap();
        let metadata = file.metadata().unwrap();
        assert_eq!(metadata.accessed().unwrap(), accessed);
        assert_eq!(metadata.modified().unwrap(), future_modified);

        let future_accessed = SystemTime::UNIX_EPOCH + Duration::from_secs(3_000_000_001);
        file.set_times(FileTimes::new().set_accessed(future_accessed)).unwrap();
        let metadata = file.metadata().unwrap();
        assert_eq!(metadata.accessed().unwrap(), future_accessed);
        assert_eq!(metadata.modified().unwrap(), future_modified);
    }

    remove_file(&path).unwrap();
}

fn test_set_times() {
    use std::fs::FileTimes;
    use std::time::{Duration, SystemTime};

    let path = utils::prepare_with_content("miri_test_fs_set_times_path.txt", b"hello");

    // Use fixed, whole-second timestamps to avoid sub-second granularity differences between
    // file systems.
    let accessed = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let modified = SystemTime::UNIX_EPOCH + Duration::from_secs(1_234_567_890);

    // Setting both timestamps round-trips through the file's metadata.
    fs::set_times(&path, FileTimes::new().set_accessed(accessed).set_modified(modified)).unwrap();
    let metadata = fs::metadata(&path).unwrap();
    assert_eq!(metadata.accessed().unwrap(), accessed);
    assert_eq!(metadata.modified().unwrap(), modified);

    // Setting only the modification time (`UTIME_OMIT` for access) leaves the access time alone.
    let newer_modified = SystemTime::UNIX_EPOCH + Duration::from_secs(2_000_000_000);
    fs::set_times(&path, FileTimes::new().set_modified(newer_modified)).unwrap();
    let metadata = fs::metadata(&path).unwrap();
    assert_eq!(metadata.accessed().unwrap(), accessed);
    assert_eq!(metadata.modified().unwrap(), newer_modified);

    // Setting neither timestamp (`UTIME_OMIT` for both) succeeds and changes nothing.
    fs::set_times(&path, FileTimes::new()).unwrap();
    let metadata = fs::metadata(&path).unwrap();
    assert_eq!(metadata.accessed().unwrap(), accessed);
    assert_eq!(metadata.modified().unwrap(), newer_modified);

    remove_file(&path).unwrap();

    // A missing file is reported as such.
    let err = fs::set_times(&path, FileTimes::new().set_modified(modified)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound);

    // With nothing to update, Linux does not even look at the path. Other systems may still
    // report the missing file.
    let res = fs::set_times(&path, FileTimes::new());
    if cfg!(target_os = "linux") {
        res.expect("`set_times` without any timestamps should always succeed on Linux");
    } else {
        assert!(res.is_ok_or(|e| e.kind() == ErrorKind::NotFound));
    }
}

fn test_set_times_nofollow() {
    use std::fs::FileTimes;
    use std::time::{Duration, SystemTime};

    if !utils::have_symlink_permission() {
        return;
    }

    let path = utils::prepare_with_content("miri_test_fs_set_times_nofollow.txt", b"hello");
    let symlink_path = utils::prepare("miri_test_fs_set_times_nofollow_symlink.txt");
    symlink_file(&path, &symlink_path).unwrap();

    let target_modified = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    let symlink_modified = SystemTime::UNIX_EPOCH + Duration::from_secs(1_234_567_890);

    // `set_times` through the symlink changes the target, `set_times_nofollow` the symlink itself.
    fs::set_times(&symlink_path, FileTimes::new().set_modified(target_modified)).unwrap();
    fs::set_times_nofollow(&symlink_path, FileTimes::new().set_modified(symlink_modified)).unwrap();
    assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), target_modified);
    assert_eq!(fs::symlink_metadata(&symlink_path).unwrap().modified().unwrap(), symlink_modified);

    // Setting neither timestamp succeeds and changes neither the symlink nor its target.
    fs::set_times_nofollow(&symlink_path, FileTimes::new()).unwrap();
    assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), target_modified);
    assert_eq!(fs::symlink_metadata(&symlink_path).unwrap().modified().unwrap(), symlink_modified);

    remove_file(&symlink_path).unwrap();
    remove_file(&path).unwrap();
}

fn test_errors() {
    let bytes = b"Hello, World!\n";
    let path = utils::prepare("miri_test_fs_errors.txt");

    // The following tests also check that the `__errno_location()` shim is working properly.
    // Opening a non-existing file should fail with a "not found" error.
    assert_eq!(ErrorKind::NotFound, File::open(&path).unwrap_err().kind());
    // Make sure we can also format this.
    let _ = format!("{0}: {0:?}", File::open(&path).unwrap_err());
    // Removing a non-existing file should fail with a "not found" error.
    assert_eq!(ErrorKind::NotFound, remove_file(&path).unwrap_err().kind());
    // Reading the metadata of a non-existing file should fail with a "not found" error.
    assert_eq!(ErrorKind::NotFound, check_metadata(bytes, &path).unwrap_err().kind());
}

fn test_rename() {
    // Renaming a file should succeed.
    let path1 = utils::prepare("miri_test_fs_rename_source.txt");
    let path2 = utils::prepare("miri_test_fs_rename_destination.txt");

    let file = File::create(&path1).unwrap();
    drop(file);

    // Renaming should succeed
    rename(&path1, &path2).unwrap();
    // Check that the old file path isn't present
    assert_eq!(ErrorKind::NotFound, path1.metadata().unwrap_err().kind());
    // Check that the file has moved successfully
    assert!(path2.metadata().unwrap().is_file());

    // Renaming a nonexistent file should fail
    assert_eq!(ErrorKind::NotFound, rename(&path1, &path2).unwrap_err().kind());

    remove_file(&path2).unwrap();
}

fn test_rename_noreplace() {
    let source = utils::prepare_with_content("miri_test_rename_noreplace_source", b"source");
    let dest = utils::prepare_with_content("miri_test_rename_noreplace_dest", b"destination");

    let err = fs::rename_noreplace(&source, &dest).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&source).unwrap(), b"source");
    assert_eq!(fs::read(&dest).unwrap(), b"destination");

    remove_file(&dest).unwrap();
    fs::rename_noreplace(&source, &dest).unwrap();
    assert!(!source.try_exists().unwrap());
    assert_eq!(fs::read(&dest).unwrap(), b"source");
    remove_file(dest).unwrap();
}

fn test_canonicalize() {
    let dir_path = utils::prepare("miri_test_fs_dir");
    create_dir(&dir_path).unwrap();
    let path = dir_path.join("test_file");
    drop(File::create(&path).unwrap());

    let p = fs::canonicalize(format!("{}/./test_file", dir_path.to_string_lossy())).unwrap();
    assert_eq!(p.to_string_lossy().find("/./"), None);

    remove_dir_all(&dir_path).unwrap();
}

fn test_directory() {
    let dir_path = utils::prepare("miri_test_fs_dir");
    // Creating a directory should succeed.
    create_dir(&dir_path).unwrap();
    // Test that the metadata of a directory is correct.
    assert!(dir_path.metadata().unwrap().is_dir());
    // Creating a directory when it already exists should fail.
    assert_eq!(ErrorKind::AlreadyExists, create_dir(&dir_path).unwrap_err().kind());

    // Create some files and dirs inside the directory
    let path_1 = dir_path.join("test_file_1");
    drop(File::create(&path_1).unwrap());
    let path_2 = dir_path.join("test_file_2");
    drop(File::create(&path_2).unwrap());
    let dir_1 = dir_path.join("test_dir_1");
    create_dir(&dir_1).unwrap();
    // Test that read_dir metadata calls succeed
    let mut dir_iter = read_dir(&dir_path).unwrap();
    assert_eq!(
        BTreeMap::from([
            (OsString::from("test_file_1"), true),
            (OsString::from("test_file_2"), true),
            (OsString::from("test_dir_1"), false)
        ]),
        (&mut dir_iter)
            .map(|e| {
                let e = e.unwrap();
                (e.file_name(), e.metadata().unwrap().is_file())
            })
            .collect::<BTreeMap<_, _>>()
    );
    // We can access the directory handle from this iterator.
    let dir_handle = dir_iter.dir().unwrap();
    drop(dir_handle.open_file("test_file_1").unwrap());
    // Deleting the directory should fail, since it is not empty.
    // Solaris/Illumos `rmdir` call set errno to EEXIST if directory contains
    // other entries than `.` and `..`.
    // https://docs.oracle.com/cd/E86824_01/html/E54765/rmdir-2.html
    let err = remove_dir(&dir_path).unwrap_err().kind();
    assert!(matches!(err, ErrorKind::AlreadyExists | ErrorKind::DirectoryNotEmpty));
    // Clean up the files in the directory
    remove_file(&path_1).unwrap();
    remove_file(&path_2).unwrap();
    remove_dir(&dir_1).unwrap();
    // Now there should be nothing left in the directory.
    let dir_iter = read_dir(&dir_path).unwrap();
    let file_names = dir_iter.map(|e| e.unwrap().file_name()).collect::<Vec<_>>();
    assert!(file_names.is_empty());

    // Deleting the directory should succeed.
    remove_dir(&dir_path).unwrap();
    // Reading the metadata of a nonexistent directory should fail with a "not found" error.
    assert_eq!(ErrorKind::NotFound, check_metadata(&[], &dir_path).unwrap_err().kind());

    // To test remove_dir_all, re-create the directory with a file and a directory in it.
    create_dir(&dir_path).unwrap();
    drop(File::create(&path_1).unwrap());
    create_dir(&path_2).unwrap();
    remove_dir_all(&dir_path).unwrap();
}

fn test_from_raw_os_error() {
    let code = 6; // not a code that std or Miri know
    let error = Error::from_raw_os_error(code);
    assert!(matches!(error.kind(), ErrorKind::Uncategorized));
    // Make sure we can also format this.
    let _ = format!("{error:?}");
}

#[cfg(unix)]
fn test_pread_pwrite() {
    use std::os::unix::fs::FileExt;

    let bytes = b"hello world";
    let path = utils::prepare_with_content("miri_test_fs_pread_pwrite.txt", bytes);
    let mut f = OpenOptions::new().read(true).write(true).open(path).unwrap();

    let mut buf1 = [0u8; 3];
    f.seek(SeekFrom::Start(5)).unwrap();

    // Check that we get expected result after seek
    f.read_exact(&mut buf1).unwrap();
    assert_eq!(&buf1, b" wo");
    f.seek(SeekFrom::Start(5)).unwrap();

    // Check pread
    f.read_exact_at(&mut buf1, 2).unwrap();
    assert_eq!(&buf1, b"llo");
    f.read_exact_at(&mut buf1, 6).unwrap();
    assert_eq!(&buf1, b"wor");

    // Ensure that cursor position is not changed
    f.read_exact(&mut buf1).unwrap();
    assert_eq!(&buf1, b" wo");
    f.seek(SeekFrom::Start(5)).unwrap();

    // Check pwrite
    f.write_all_at(b" mo", 6).unwrap();

    let mut buf2 = [0u8; 11];
    f.read_exact_at(&mut buf2, 0).unwrap();
    assert_eq!(&buf2, b"hello  mold");

    // Ensure that cursor position is not changed
    f.read_exact(&mut buf1).unwrap();
    assert_eq!(&buf1, b"  m");
}

// Solaris does not support per-handle file locking.
#[cfg(not(target_os = "solaris"))]
fn test_flock() {
    let bytes = b"Hello, World!\n";
    let path = utils::prepare_with_content("miri_test_fs_flock.txt", bytes);
    let file1 = OpenOptions::new().read(true).write(true).open(&path).unwrap();
    let file2 = OpenOptions::new().read(true).write(true).open(&path).unwrap();

    // Test that we can apply many shared locks.
    file1.lock_shared().unwrap();
    file2.lock_shared().unwrap();
    // Test that shared lock prevents exclusive lock.
    assert!(matches!(file1.try_lock().unwrap_err(), fs::TryLockError::WouldBlock));
    // Unlock both files.
    file1.unlock().unwrap();
    file2.unlock().unwrap();

    // Take exclusive lock.
    file1.lock().unwrap();
    // Test that shared lock prevents exclusive and shared locks.
    assert!(matches!(file2.try_lock().unwrap_err(), fs::TryLockError::WouldBlock));
    assert!(matches!(file2.try_lock_shared().unwrap_err(), fs::TryLockError::WouldBlock));
    // Unlock exclusive lock.
    file1.unlock().unwrap();
}

/// Test vectored reads and vectored writes.
fn test_readv_writev() {
    let bytes = b"hello world!";
    let path = utils::prepare_with_content("miri_test_fs_readv_writev.txt", bytes);
    let mut f = OpenOptions::new().read(true).write(true).open(path).unwrap();

    let mut read_buffer = [0u8; 10];
    let (buffer1, buffer2) = read_buffer.split_at_mut(5);

    let bytes_read =
        f.read_vectored(&mut [IoSliceMut::new(buffer1), IoSliceMut::new(buffer2)]).unwrap();

    // Vectored read should read at least a byte.
    assert!(bytes_read > 0);
    assert_eq!(read_buffer[0..bytes_read], bytes[0..bytes_read]);

    let write_buffer = b"some additional bytes";
    let (buffer1, buffer2) = write_buffer.split_at(write_buffer.len() / 2);

    let bytes_written = f.write_vectored(&[IoSlice::new(buffer1), IoSlice::new(buffer2)]).unwrap();

    // Vectored write should write at least a byte.
    assert!(bytes_written > 0);

    // Reset file cursor to read the written bytes.
    f.seek(SeekFrom::Start(bytes_read as u64)).unwrap();
    let mut written_bytes = vec![0u8; bytes_written];
    f.read_exact(&mut written_bytes).unwrap();
    assert_eq!(written_bytes.as_slice(), &write_buffer[0..bytes_written]);
}

/// Test vectored reads and vectored writes with byte offsets.
///
/// **Note**: We skip this test on Solaris targets because Solaris doesn't
/// have `preadv`/`pwritev`.
#[cfg(all(unix, not(target_os = "solaris")))]
fn test_preadv_pwritev() {
    use std::os::unix::fs::FileExt;

    let bytes = b"hello world!";
    let path = utils::prepare_with_content("miri_test_fs_preadv_pwritev.txt", bytes);
    let mut f = OpenOptions::new().read(true).write(true).open(path).unwrap();

    const OFFSET: usize = 2;

    let mut read_buffer = [0u8; 10];
    let (buffer1, buffer2) = read_buffer.split_at_mut(5);

    let bytes_read = f
        .read_vectored_at(&mut [IoSliceMut::new(buffer1), IoSliceMut::new(buffer2)], OFFSET as u64)
        .unwrap();

    // Vectored read should read at least a byte at the provided offset.
    assert!(bytes_read > 0);
    assert_eq!(read_buffer[0..bytes_read], bytes[OFFSET..(bytes_read + OFFSET)]);

    let write_buffer = b"some additional bytes";
    let (buffer1, buffer2) = write_buffer.split_at(write_buffer.len() / 2);

    let bytes_written = f
        .write_vectored_at(
            &[IoSlice::new(buffer1), IoSlice::new(buffer2)],
            (bytes.len() + OFFSET) as u64,
        )
        .unwrap();

    // Vectored write should write at least a byte at the provided offset.
    assert!(bytes_written > 0);

    // Reset file cursor to read the written bytes. We move the cursor
    // to include the offset.
    f.seek(SeekFrom::Start((bytes.len() + OFFSET) as u64)).unwrap();
    let mut written_bytes = vec![0u8; bytes_written];
    f.read_exact(&mut written_bytes).unwrap();
    assert_eq!(written_bytes.as_slice(), &write_buffer[0..bytes_written]);
}

fn test_symlink() {
    if !utils::have_symlink_permission() {
        return;
    }

    let bytes = b"Hello, World!\n";
    let path = utils::prepare_with_content("miri_test_fs_link_target.txt", bytes);
    let symlink_path = utils::prepare("miri_test_fs_symlink.txt");

    // Creating a symbolic link should succeed.
    symlink_file(&path, &symlink_path).unwrap();
    // Test that the symbolic link has the same contents as the file.
    let contents = fs::read(&symlink_path).unwrap();
    assert_eq!(&contents, bytes);

    // Test that metadata of a symbolic link (i.e., the file it points to) is correct.
    check_metadata(bytes, &symlink_path).unwrap();
    // Test that the metadata of a symbolic link is correct when not following it.
    assert!(symlink_path.symlink_metadata().unwrap().file_type().is_symlink());
    assert!(symlink_path.is_symlink());
    assert!(symlink_path.is_file()); // following the symlink
    assert!(!path.is_symlink());
    // Check that we can follow the link.
    assert_eq!(fs::read_link(&symlink_path).unwrap(), path);
    // Removing symbolic link should succeed.
    remove_file(&symlink_path).unwrap();
    // And it should remove the link, not the target!
    assert!(path.is_file());
    assert!(!symlink_path.exists());

    // Relative paths are interpreted relative to the symlink.
    let dirpath = utils::prepare("miri_test_fs_link_dir");
    fs::create_dir(&dirpath).unwrap();
    let symlink_path2 = dirpath.join("link");
    // `/` in symlink target does not work natively on Windows hosts!
    symlink_file(PathBuf::from("..").join("miri_test_fs_link_target.txt"), &symlink_path2).unwrap();
    let contents = fs::read(&symlink_path2).unwrap();
    assert_eq!(&contents, bytes);
    remove_file(&symlink_path2).unwrap();

    // Also test directory symlinks as that makes a difference on Windows hosts.
    symlink_dir("miri_test_fs_link_dir", &symlink_path).unwrap();
    fs::read_dir(&symlink_path).unwrap();
    assert!(symlink_path.is_symlink());
    assert!(symlink_path.is_dir());
    // Symlinks to dirs are more like files on Linux, and more like dirs on Windows.
    if cfg!(windows) {
        let err = remove_file(&symlink_path).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::PermissionDenied);
        remove_dir(&symlink_path).unwrap();
    } else {
        let err = remove_dir(&symlink_path).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotADirectory);
        remove_file(&symlink_path).unwrap();
    }
    assert!(!symlink_path.exists());

    // Cleanup.
    remove_file(&path).unwrap();
    remove_dir(&dirpath).unwrap();
}

fn test_hard_link() {
    let source = utils::prepare_with_content("miri_test_fs_hard_link_source.txt", b"hello");
    let link = utils::prepare("miri_test_fs_hard_link_link.txt");

    fs::hard_link(&source, &link).unwrap();

    // Verify that the hard link works:
    // Modifications to one are visible through the other.
    fs::write(&source, b"hello world").unwrap();
    let contents = fs::read(&link).unwrap();
    assert_eq!(contents, b"hello world");

    // Only on Unix: verify both files have same inode
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let source_meta = std::fs::metadata(&source).unwrap();
        let link_meta = std::fs::metadata(&link).unwrap();
        assert_eq!(source_meta.ino(), link_meta.ino());
    }

    // Test error: link already exists
    assert_eq!(ErrorKind::AlreadyExists, fs::hard_link(&source, &link).unwrap_err().kind());

    // Cleanup after test
    remove_file(&source).unwrap();
    remove_file(&link).unwrap();
}

fn test_directory_handle() {
    let dirname = utils::prepare("miri_test_directory_handle");
    assert!(dirname.is_absolute());
    fs::create_dir(&dirname).unwrap();
    let filename = dirname.join("file.txt");
    fs::write(&filename, b"hello").unwrap();

    let dir = fs::Dir::open(&dirname).unwrap();
    assert!(dir.self_metadata().unwrap().is_dir());
    let _dbg = format!("{dir:?}"); // ensure we have the shims for this

    let stat = dir.metadata("file.txt").unwrap();
    assert!(stat.is_file());
    assert!(stat.len() == 5);
    if cfg!(unix) {
        // Windows does not seem to support opening an absolute path relative to a `Dir`.
        // FIXME: is that intentional? <https://github.com/rust-lang/rust/issues/163923>
        let stat = dir.metadata(&filename).unwrap(); // absolute path
        assert!(stat.is_file());
        assert!(stat.len() == 5);
    }

    if cfg!(unix) {
        // Windows actually succeeds when opening a file as a directory.
        // FIXME: is that intentional? <https://github.com/rust-lang/rust/issues/163926>
        let err = fs::Dir::open(&filename).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotADirectory);
    }

    let mut file = dir.open_file("file.txt").unwrap();
    let mut data = Vec::new();
    file.read_to_end(&mut data).unwrap();
    assert_eq!(&data, b"hello");

    let err = dir
        .open_file_with("file.txt", OpenOptions::new().write(true).create_new(true))
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::AlreadyExists);

    dir.create_dir("subdir").unwrap();
    let subdir = dir.open_dir("subdir").unwrap();

    // Close the file before going on. Windows hosts may refuse to rename a file that is still open.
    drop(file);
    // Move the file between directory handles and check that its contents survive at the new path.
    dir.rename("file.txt", &subdir, "renamed.txt").unwrap();
    assert!(!filename.exists());
    let renamed = dirname.join("subdir").join("renamed.txt");
    assert_eq!(fs::read(&renamed).unwrap(), b"hello");
    subdir.remove_file("renamed.txt").unwrap();
    assert!(!renamed.exists());

    drop(subdir);
    dir.remove_dir("subdir").unwrap();
    assert!(!dirname.join("subdir").exists());
}

fn test_fs_set_permissions() {
    let file = utils::prepare("miri_test_fs_set_permissions.txt");
    drop(File::create(&file).unwrap());

    // Make file read-only
    let mut p = fs::metadata(&file).unwrap().permissions();
    assert!(!p.readonly());
    p.set_readonly(true);
    fs::set_permissions(&file, p.clone()).unwrap();
    assert!(fs::metadata(&file).unwrap().permissions().readonly());

    // Make it writable again
    p.set_readonly(false);
    fs::set_permissions(&file, p.clone()).unwrap();
    assert!(!fs::metadata(&file).unwrap().permissions().readonly());

    // Test error for non-existing file
    match fs::set_permissions(&file.with_file_name("foo"), p) {
        Ok(..) => panic!("wanted an error"),
        Err(err) => assert_eq!(err.kind(), ErrorKind::NotFound),
    }
}

fn test_set_permissions_nofollow() {
    let path = utils::prepare_with_content("miri_test_fs_set_permissions_nofollow.txt", b"hello");

    let mut permissions = fs::metadata(&path).unwrap().permissions();
    permissions.set_readonly(true);
    fs::set_permissions_nofollow(&path, permissions.clone()).unwrap();
    assert!(fs::metadata(&path).unwrap().permissions().readonly());

    permissions.set_readonly(false);
    if utils::have_symlink_permission() {
        let link = utils::prepare("miri_test_fs_set_permissions_nofollow.link");
        symlink_file(&path, &link).unwrap();
        // Behavior depends on the host: on Linux, we get an error;
        // on BSD, it changes the permissions of the link itself.
        if let Err(err) = fs::set_permissions_nofollow(&link, permissions) {
            assert_eq!(err.kind(), ErrorKind::Unsupported);
        }
        // But either way, the file is still readonly.
        assert!(fs::metadata(&path).unwrap().permissions().readonly());
        fs::remove_file(link).unwrap();
    }
}

fn test_file_set_permissions() {
    let path = utils::prepare("miri_test_file_set_permissions.txt");

    let file = File::create(&path).unwrap();
    let attr = fs::metadata(&path).unwrap();
    assert!(!attr.permissions().readonly());
    let mut p = attr.permissions();
    p.set_readonly(true);
    file.set_permissions(p.clone()).unwrap();
    let attr = fs::metadata(&path).unwrap();
    assert!(attr.permissions().readonly());

    p.set_readonly(false);
    file.set_permissions(p).unwrap();
}

fn test_copy() {
    // This efficiently allocates a lot of zeros, even in Miri.
    let mut bytes = vec![0u8; 10_000];
    // Make it not all-zero so we notice if some data goes missing.
    for i in 0..200u8 {
        bytes[(i as usize) * 47] = i;
    }

    let src_path = utils::prepare_with_content("miri_test_fs_copy_src.txt", &bytes);
    let dst_path = utils::prepare("miri_test_fs_copy_dst.txt");
    assert_eq!(fs::copy(&src_path, &dst_path).unwrap(), bytes.len() as u64);
    assert_eq!(fs::read(&dst_path).unwrap(), bytes);
    fs::remove_file(&src_path).unwrap();
    fs::remove_file(&dst_path).unwrap();
}
