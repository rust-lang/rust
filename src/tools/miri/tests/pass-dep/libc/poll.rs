//@ignore-target: windows # no libc
//@compile-flags: -Zmiri-fixed-schedule
//@run-native

use std::thread;
use std::time::{Duration, Instant};

#[path = "../../utils/libc.rs"]
mod libc_utils;
use libc_utils::*;

const TEST_BYTES: &[u8] = b"these are some test bytes!";

fn yield_now() {
    if cfg!(miri) {
        // We control the scheduler so we know this is enough.
        thread::yield_now();
    } else {
        // Without scheduler control, we hope that sleeping a bit is enough.
        thread::sleep(Duration::from_millis(10));
    }
}

fn main() {
    test_poll_returns_masked();
    test_poll_already_fulfilled();
    test_poll_block_without_events();
    test_poll_readiness_update();
    test_poll_negative_fd_interest();
    test_poll_invalid_non_negative_fd_interest();
    test_poll_zero_timeout();
    test_poll_nfds_too_big();
    test_readiness_event_after_poll_blocked();
    test_poll_race();
    test_poll_error();
    test_poll_hup();
}

/// Test that the readiness written into the `revents` field on an interest
/// is masked with the relevant readiness of the interest.
fn test_poll_returns_masked() {
    let mut fds = [-1, -1];
    unsafe { errno_check(libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr())) };

    // Write some data into `fds[1]` such that `fds[0]` becomes readable.
    unsafe {
        errno_result(libc::write(fds[1], TEST_BYTES.as_ptr().cast(), TEST_BYTES.len())).unwrap()
    };

    let mut interests = [libc::pollfd { fd: fds[0], events: libc::POLLOUT, revents: 0 }];
    let ready = unsafe {
        errno_result(libc::poll(interests.as_mut_ptr(), interests.len() as libc::nfds_t, -1))
            .unwrap()
    };
    assert_eq!(ready, 1);
    // Ensure that the correct `revents` has been set.
    // Because we're only interested in the writable readiness, the readable
    // readiness should not be written into the `revents` field.
    assert_eq!(interests[0].revents, libc::POLLOUT);
}

/// Test that the `poll` call returns a ready event when the
/// provided interest is already fulfilled before calling `poll`.
fn test_poll_already_fulfilled() {
    let mut fds = [-1, -1];
    unsafe { errno_check(libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr())) };

    let mut interests =
        [libc::pollfd { fd: fds[0], events: libc::POLLIN | libc::POLLOUT, revents: 0 }];
    let ready = unsafe {
        errno_result(libc::poll(interests.as_mut_ptr(), interests.len() as libc::nfds_t, -1))
            .unwrap()
    };
    assert_eq!(ready, 1);
    // Ensure that the correct `revents` has been set.
    assert_eq!(interests[0].revents, libc::POLLOUT);
}

/// Test that the `poll` blocks and returns zero when
/// none of the provided interests get fulfilled.
fn test_poll_block_without_events() {
    let mut fds = [-1, -1];
    unsafe { errno_check(libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr())) };

    let mut interests = [libc::pollfd { fd: fds[0], events: libc::POLLIN, revents: 1 }];
    let before = Instant::now();
    let ready = unsafe {
        errno_result(libc::poll(interests.as_mut_ptr(), interests.len() as libc::nfds_t, 50))
            .unwrap()
    };
    assert_eq!(ready, 0);
    // Because the interest wasn't fulfilled, it's ready events should be zeroed.
    assert_eq!(interests[0].revents, 0);
    // Ensure that the `poll` blocked at least for 50ms.
    assert!(before.elapsed() > Duration::from_millis(50))
}

/// Test that the `poll` blocks when the requested interests are not
/// fulfilled at creation. This also tests that the `poll` unblocks
/// once the readiness of a registered fd changes.
fn test_poll_readiness_update() {
    let mut fds = [-1, -1];
    unsafe { errno_check(libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr())) };

    let t1 = thread::spawn(move || {
        // Yield to main thread to ensure it's blocked on `poll` before we write into the socket.
        yield_now();

        unsafe {
            errno_result(libc::write(fds[1], TEST_BYTES.as_ptr().cast(), TEST_BYTES.len())).unwrap()
        }
    });

    let mut interests = [libc::pollfd { fd: fds[0], events: libc::POLLIN, revents: 0 }];
    let ready = unsafe {
        errno_result(libc::poll(interests.as_mut_ptr(), interests.len() as libc::nfds_t, 150))
            .unwrap()
    };
    assert_eq!(ready, 1);
    // Ensure that the correct `revents` has been set.
    assert_eq!(interests[0].revents, libc::POLLIN);

    t1.join().unwrap();
}

/// Test that interests in negative file descriptors are ignored and
/// aren't treated as fulfilled.
fn test_poll_negative_fd_interest() {
    let mut interests = [libc::pollfd { fd: -1, events: libc::POLLHUP, revents: 0 }];

    let ready = unsafe {
        errno_result(libc::poll(interests.as_mut_ptr(), interests.len() as libc::nfds_t, 10))
            .unwrap()
    };
    // Interests in negative file descriptors should just be ignored but not be
    // treated as fulfilled. The `poll` should thus time out without any interest
    // being fulfilled.
    assert_eq!(ready, 0);
}

/// Test that the `poll` invocation correctly sets `revents` to POLLNVAL
/// when an invalid non-negative file descriptor is provided, and that
/// `poll` instantly returns.
fn test_poll_invalid_non_negative_fd_interest() {
    let mut interests = [libc::pollfd { fd: 1337, events: libc::POLLHUP, revents: 0 }];

    // We provide an "infinite" timeout because interests in invalid non-negative file descriptors
    // are considered fulfilled and the `poll` invocation should thus instantly return.
    let ready = unsafe {
        errno_result(libc::poll(interests.as_mut_ptr(), interests.len() as libc::nfds_t, -1))
            .unwrap()
    };
    assert_eq!(ready, 1);
    // Ensure that the `revents` has correctly been set to POLLNVAL since this file
    // descriptor should not exist.
    assert_eq!(interests[0].revents, libc::POLLNVAL);
}

/// Test that calling `poll` with a zero timeout doesn't block the thread
/// (or at least not for too long).
fn test_poll_zero_timeout() {
    let mut fds = [-1, -1];
    unsafe { errno_check(libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr())) };

    let mut interests = [libc::pollfd { fd: fds[0], events: libc::POLLIN, revents: 0 }];
    let before = Instant::now();
    let ready = unsafe {
        errno_result(libc::poll(interests.as_mut_ptr(), interests.len() as libc::nfds_t, 0))
            .unwrap()
    };
    assert_eq!(ready, 0);
    // The `poll` should not block; since CI can be slow
    // we just assert that it didn't block for more than 100ms.
    assert!(before.elapsed() < Duration::from_millis(100))
}

/// Test that `poll` fails with EINVAL when `nfds` is larger than the open file limit.
/// Miri used to ICE here because it read `nfds` as a signed integer.
fn test_poll_nfds_too_big() {
    let err = unsafe {
        errno_result(libc::poll(std::ptr::null_mut(), libc::nfds_t::MAX, 0)).unwrap_err()
    };
    assert_eq!(err.raw_os_error(), Some(libc::EINVAL));
}

/// Before <https://github.com/rust-lang/miri/pull/5172> Miri would ICE when
/// any file description readiness is updated after a `poll` invocation has
/// blocked.
fn test_readiness_event_after_poll_blocked() {
    let mut fds = [-1, -1];
    unsafe { errno_check(libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr())) };

    let t1 = thread::spawn(move || {
        // Yield to main thread to ensure it's blocked on `poll` before we write into the socket.
        yield_now();

        unsafe {
            errno_result(libc::write(fds[1], TEST_BYTES.as_ptr().cast(), TEST_BYTES.len())).unwrap()
        }
    });

    let mut interests = [libc::pollfd { fd: fds[0], events: libc::POLLIN, revents: 1 }];
    let ready = unsafe {
        errno_result(libc::poll(interests.as_mut_ptr(), interests.len() as libc::nfds_t, -1))
            .unwrap()
    };
    assert_eq!(ready, 1);

    // Update the file description readiness of `fds[0]` and `fds[1]`. This is used to ICE.
    unsafe {
        errno_result(libc::write(fds[0], TEST_BYTES.as_ptr().cast(), TEST_BYTES.len())).unwrap()
    };

    t1.join().unwrap();
}

// This test shows a data race before poll had vector clocks added.
fn test_poll_race() {
    let mut fds = [-1, -1];
    unsafe { errno_check(libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr())) };

    static mut VAL: u8 = 0;
    let thread1 = thread::spawn(move || {
        // Write to the static mut variable.
        unsafe { VAL = 1 };
        // Write to `fds[0]` which makes `fds[1]` readable.
        write_all(fds[0], TEST_BYTES).unwrap();
    });
    // Make the other thread go first.
    yield_now();
    // Wait for `fds[1]` to be come readable.
    let mut interests = [libc::pollfd { fd: fds[1], events: libc::POLLIN, revents: 0 }];
    let ready = unsafe {
        errno_result(libc::poll(interests.as_mut_ptr(), interests.len() as libc::nfds_t, -1))
            .unwrap()
    };
    assert_eq!(ready, 1);
    assert_eq!(interests[0].revents, libc::POLLIN);
    // Read from the static mut variable.
    assert_eq!(unsafe { VAL }, 1);
    thread1.join().unwrap();
}

fn test_poll_error() {
    // Create a socketpair instance.
    let mut fds = [-1, -1];
    errno_check(unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr()) });

    // Write to fds[0]
    libc_utils::write_all(fds[0], b"abcde").unwrap();

    // Close fds[1].
    // On Linux, POLLERR will be triggered if we close peer fd that still has data in its read
    // buffer. BSD however does not match that.
    errno_check(unsafe { libc::close(fds[1]) });

    // Check poll state. POLLERR and POLLHUP are ignored in `events` and always checked.
    let mut interests =
        [libc::pollfd { fd: fds[0], events: libc::POLLOUT | libc::POLLIN, revents: 0 }];
    let ready = unsafe {
        errno_result(libc::poll(interests.as_mut_ptr(), interests.len() as libc::nfds_t, -1))
            .unwrap()
    };
    assert_eq!(ready, 1);
    assert_eq!(
        interests[0].revents,
        // POLLERR is very hard to trigger on BSD. Miri tries to match native behavior.
        // Also, only Linux seems to set POLLOUT when writes immediately return an error.
        if cfg!(any(target_os = "freebsd", target_vendor = "apple")) {
            libc::POLLIN | libc::POLLHUP
        } else {
            libc::POLLOUT | libc::POLLIN | libc::POLLHUP | libc::POLLERR
        }
    );
}

fn test_poll_hup() {
    // RDHUP does not exist on macos / Solaris.
    const POLLRDHUP: i16 = cfg_select! {
        any(target_os = "solaris", target_vendor = "apple") => 0,
        _ => libc::POLLRDHUP,
    };

    // Create a socketpair instance.
    let mut fds = [-1, -1];
    errno_check(unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr()) });

    // Write to fds[0]
    libc_utils::write_all(fds[0], b"abcde").unwrap();
    // Read all that. This means there is no data in the read buffer, so no POLLERR.
    libc_utils::read_exact_array::<5>(fds[1]).unwrap();

    // Close fds[1].
    errno_check(unsafe { libc::close(fds[1]) });

    // Check poll state. POLLHUP is always checked.
    let mut interests =
        [libc::pollfd { fd: fds[0], events: libc::POLLOUT | libc::POLLIN | POLLRDHUP, revents: 0 }];
    let ready = unsafe {
        errno_result(libc::poll(interests.as_mut_ptr(), interests.len() as libc::nfds_t, -1))
            .unwrap()
    };
    assert_eq!(ready, 1);
    assert_eq!(
        interests[0].revents,
        // Only Linux seems to set POLLOUT when writes immediately return an error.
        if cfg!(any(target_os = "freebsd", target_vendor = "apple")) {
            libc::POLLIN | libc::POLLHUP | POLLRDHUP
        } else {
            libc::POLLOUT | libc::POLLIN | libc::POLLHUP | POLLRDHUP
        }
    );
}
