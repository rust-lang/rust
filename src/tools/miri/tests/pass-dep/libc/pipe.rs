//@ignore-target: windows # No libc pipe on Windows
// test_race depends on a deterministic schedule.
//@compile-flags: -Zmiri-fixed-schedule
//@run-native
use std::thread;

#[path = "../../utils/libc.rs"]
mod libc_utils;
use libc_utils::*;

fn yield_now() {
    if cfg!(miri) {
        // We control the scheduler so we know this is enough.
        thread::yield_now();
    } else {
        // Without scheduler control, we hope that sleeping a bit is enough.
        thread::sleep(std::time::Duration::from_millis(10));
    }
}

fn main() {
    test_pipe();
    test_pipe_threaded();
    test_race();
    test_pipe_array();
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "illumos",
        target_os = "freebsd",
        target_os = "solaris"
    ))]
    // `pipe2` only exists in some specific os.
    test_pipe2();
    test_pipe_setfl_getfl();
    #[cfg(not(any(target_os = "solaris", target_os = "illumos")))]
    test_pipe_ioctl_fionbio();
    test_pipe_fcntl_threaded();
    test_send_recv();
}

fn test_pipe() {
    let mut fds = [-1, -1];
    errno_check(unsafe { libc::pipe(fds.as_mut_ptr()) });

    // Read size == data available in buffer.
    let data = b"12345";
    write_all(fds[1], data).unwrap();
    let buf3 = read_exact_array::<5>(fds[0]).unwrap();
    assert_eq!(&buf3, data);

    // Read size > data available in buffer.
    let data = b"123";
    write_all(fds[1], data).unwrap();
    let mut buf4: [u8; 5] = [0; 5];
    let (part1, rest) = read_partial(fds[0], &mut buf4).unwrap();
    assert_eq!(part1[..], data[..part1.len()]);
    // Write 2 more bytes so we can exactly fill the `rest`.
    write_all(fds[1], b"34").unwrap();
    read_exact(fds[0], rest).unwrap();
}

fn test_pipe_threaded() {
    let mut fds = [-1, -1];
    errno_check(unsafe { libc::pipe(fds.as_mut_ptr()) });

    let thread1 = thread::spawn(move || {
        let buf = read_exact_array::<5>(fds[0]).unwrap();
        assert_eq!(&buf, b"abcde");
    });
    yield_now();
    write_all(fds[1], b"abcde").unwrap();
    thread1.join().unwrap();

    // Read and write from different direction
    let thread2 = thread::spawn(move || {
        yield_now();
        write_all(fds[1], b"12345").unwrap();
        errno_check(unsafe { libc::close(fds[1]) }); // signal EOF
    });
    let buf = read_to_end(fds[0]).unwrap();
    assert_eq!(&buf, b"12345");
    thread2.join().unwrap();
}

// FIXME(static_mut_refs): use raw pointers instead of references
#[allow(static_mut_refs)]
fn test_race() {
    static mut VAL: u8 = 0;
    let mut fds = [-1, -1];
    errno_check(unsafe { libc::pipe(fds.as_mut_ptr()) });
    let thread1 = thread::spawn(move || {
        // write() from the main thread will occur before the read() here
        // because preemption is disabled and the main thread yields after write().
        let buf = read_exact_array::<1>(fds[0]).unwrap();
        assert_eq!(&buf, b"a");
        // The read above establishes a happens-before so it is now safe to access this global variable.
        unsafe { assert_eq!(VAL, 1) };
    });
    unsafe { VAL = 1 };
    write_all(fds[1], b"a").unwrap();
    thread1.join().unwrap();
}

fn test_pipe_array() {
    // Declare `pipe` to take an array rather than a `*mut i32`.
    extern "C" {
        fn pipe(pipefd: &mut [i32; 2]) -> i32;
    }

    let mut fds: [i32; 2] = [0; 2];
    assert_eq!(unsafe { pipe(&mut fds) }, 0);
}

/// Test if pipe2 (including the O_NONBLOCK flag) is supported.
#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "illumos",
    target_os = "freebsd",
    target_os = "solaris"
))]
fn test_pipe2() {
    let mut fds = [-1, -1];
    errno_check(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_NONBLOCK) });
}

/// Basic test for pipe fcntl's F_SETFL and F_GETFL flag.
fn test_pipe_setfl_getfl() {
    if cfg!(all(not(miri), target_os = "freebsd")) {
        // FIXME: Pipes are bidirectional on FreeBSD but Miri's shim implements them as
        // unidirectional channel. Until we implement FreeBSD's pipe extension in Miri
        // we skip this test.
        // See <https://github.com/rust-lang/miri/issues/5352>
        return;
    }

    // Initialise pipe fds.
    let mut fds = [-1, -1];
    errno_check(unsafe { libc::pipe(fds.as_mut_ptr()) });

    // Both sides should either have O_RONLY or O_WRONLY.
    assert_eq!(
        errno_result(unsafe { libc::fcntl(fds[0], libc::F_GETFL) }).unwrap(),
        libc::O_RDONLY
    );
    assert_eq!(
        errno_result(unsafe { libc::fcntl(fds[1], libc::F_GETFL) }).unwrap(),
        libc::O_WRONLY
    );

    // Add the O_NONBLOCK flag with F_SETFL.
    errno_check(unsafe { libc::fcntl(fds[0], libc::F_SETFL, libc::O_NONBLOCK) });

    // Test if the O_NONBLOCK flag is successfully added.
    assert_eq!(
        errno_result(unsafe { libc::fcntl(fds[0], libc::F_GETFL) }).unwrap(),
        libc::O_RDONLY | libc::O_NONBLOCK
    );

    // The other side remains unchanged.
    assert_eq!(
        errno_result(unsafe { libc::fcntl(fds[1], libc::F_GETFL) }).unwrap(),
        libc::O_WRONLY
    );

    // Test if O_NONBLOCK flag can be unset.
    // Flags are shared among all file descriptors referring to the same file description.
    let fd0_dup = unsafe { errno_result(libc::dup(fds[0])).unwrap() };
    errno_check(unsafe { libc::fcntl(fds[0], libc::F_SETFL, 0) });
    assert_eq!(
        errno_result(unsafe { libc::fcntl(fd0_dup, libc::F_GETFL) }).unwrap(),
        libc::O_RDONLY
    );

    // Test if ignored flags are indeed ignored.
    errno_check(unsafe {
        libc::fcntl(
            fds[0],
            libc::F_SETFL,
            libc::O_RDWR
                | libc::O_CREAT
                | libc::O_EXCL
                | libc::O_NOCTTY
                | libc::O_TRUNC
                | libc::O_NONBLOCK,
        )
    });
    assert_eq!(
        errno_result(unsafe { libc::fcntl(fds[0], libc::F_GETFL) }).unwrap(),
        libc::O_NONBLOCK | libc::O_RDONLY
    );
}

/// Test changing the blocking state of one end of a pipe using the `ioctl(fd, FIONBIO, ...)` syscall.
#[cfg(not(any(target_os = "solaris", target_os = "illumos")))]
fn test_pipe_ioctl_fionbio() {
    let mut fds = [-1, -1];
    errno_check(unsafe { libc::pipe(fds.as_mut_ptr()) });

    unsafe {
        // Change socket to be non-blocking.
        let mut value = 1 as libc::c_int;
        errno_check(libc::ioctl(fds[0], libc::FIONBIO, &mut value));
    }

    let flags_read_end = unsafe { errno_result(libc::fcntl(fds[0], libc::F_GETFL)).unwrap() };
    let flags_write_end = unsafe { errno_result(libc::fcntl(fds[1], libc::F_GETFL)).unwrap() };
    // Ensure that the read end is really non-blocking.
    assert_eq!(flags_read_end & libc::O_NONBLOCK, libc::O_NONBLOCK);
    // Ensure that the write end is still blocking.
    assert_eq!(flags_write_end & libc::O_NONBLOCK, 0);

    unsafe {
        // Change read end back to be blocking.
        let mut value = 0 as libc::c_int;
        errno_check(libc::ioctl(fds[0], libc::FIONBIO, &mut value));
    }

    let flags = unsafe { errno_result(libc::fcntl(fds[0], libc::F_GETFL)).unwrap() };
    // Ensure that the read end is really blocking.
    assert_eq!(flags & libc::O_NONBLOCK, 0);
}

/// Test the behaviour of F_SETFL/F_GETFL when a fd is blocking.
/// The expected execution is:
/// 1. Main thread blocks on fds[0] `read`.
/// 2. Thread 1 sets O_NONBLOCK flag on fds[0],
///    checks the value of F_GETFL,
///    then writes to fds[1] to unblock main thread's `read`.
fn test_pipe_fcntl_threaded() {
    let mut fds = [-1, -1];
    errno_check(unsafe { libc::pipe(fds.as_mut_ptr()) });
    let thread1 = thread::spawn(move || {
        // The O_NONBLOCK flag is not set initially. We only check that bit as other parts of the
        // flags differ on FreeBSD due to bidirectional pipes.
        let flags = errno_result(unsafe { libc::fcntl(fds[0], libc::F_GETFL) }).unwrap();
        assert!(flags & libc::O_NONBLOCK == 0);

        // Add O_NONBLOCK flag while pipe is still blocked on read.
        errno_check(unsafe { libc::fcntl(fds[0], libc::F_SETFL, libc::O_NONBLOCK) });

        // Check the new flag value while the main thread is still blocked on fds[0].
        let flags = errno_result(unsafe { libc::fcntl(fds[0], libc::F_GETFL) }).unwrap();
        assert!(flags & libc::O_NONBLOCK != 0);

        // The write below will unblock the `read` in main thread: even though
        // the socket is now "non-blocking", the shim needs to deal correctly
        // with threads that were blocked before the socket was made non-blocking.
        write_all(fds[1], b"abcde").unwrap();
    });
    // The `read` below will block.
    let buf = read_exact_array::<5>(fds[0]).unwrap();
    thread1.join().unwrap();
    assert_eq!(&buf, b"abcde");
}

/// `send` and `recv` should fail on pipes as they are not sockets.
/// Since pipes are implemented using virtual sockets in Miri, we test
/// that those operations correctly fail.
fn test_send_recv() {
    let mut fds = [-1, -1];
    errno_check(unsafe { libc::pipe(fds.as_mut_ptr()) });

    let mut buffer = [1u8; 16];

    let err = unsafe {
        errno_result(libc::send(fds[0], buffer.as_mut_ptr().cast(), buffer.len(), 0)).unwrap_err()
    };
    // `send` should fail because the pipe isn't a socket.
    assert_eq!(err.raw_os_error(), Some(libc::ENOTSOCK));

    let err = unsafe {
        errno_result(libc::recv(fds[0], buffer.as_mut_ptr().cast(), buffer.len(), 0)).unwrap_err()
    };
    // `recv` should fail because the pipe isn't a socket.
    assert_eq!(err.raw_os_error(), Some(libc::ENOTSOCK));
}
