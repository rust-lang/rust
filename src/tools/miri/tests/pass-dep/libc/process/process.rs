//@ignore-target: windows android # No posix_spawnp
//@ignore-target: solaris # `std::process::Command::spawn` implemented without `posix_spawnp`, might have a reason
//@compile-flags: -Zmiri-disable-isolation
//@run-native

use std::ffi::CStr;
use std::mem::MaybeUninit;
use std::ptr;
use std::thread::sleep;
use std::time::Duration;

fn main() {
    // Open a pipe, just to ensure that this does not trigger a non-CLOEXEC warning.
    let _pipe = std::io::pipe().unwrap();

    test_pid_null();
    test_path_empty();
    test_path_wrong();
    test_envp_null();
    test_envp_empty();
    test_file_actions_init_destroy();
    test_attr_init_destroy();
    test_file_actions_and_attr_unmodified();
    test_attr_setflags();
}

// some valid default arguments
const PATH: &CStr = c"echo";

fn test_pid_null() {
    let path = PATH;
    let a0 = PATH;
    let a1 = c"test_pid_null";
    let argv: [*mut libc::c_char; 3] =
        [a0.as_ptr() as *mut _, a1.as_ptr() as *mut _, ptr::null_mut()];

    unsafe {
        let ret = libc::posix_spawnp(
            /* pid */ ptr::null_mut(),
            /* path */ path.as_ptr(),
            /* file_actions */ ptr::null(),
            /* attrp */ ptr::null(),
            /* argv */ argv.as_ptr(),
            /* envp */ ptr::null(),
        );
        assert_eq!(ret, 0);
    }
    // FIXME: No support for waiting for a process,
    // so instead sleep to give the process time to finish.
    sleep(Duration::from_millis(100));
}

fn test_path_empty() {
    let path = c"";
    let a0 = c"";
    let a1 = c"test_path_empty";
    let argv: [*mut libc::c_char; 3] =
        [a0.as_ptr() as *mut _, a1.as_ptr() as *mut _, ptr::null_mut()];

    unsafe {
        let ret = libc::posix_spawnp(
            /* pid */ ptr::null_mut(),
            /* path */ path.as_ptr(),
            /* file_actions */ ptr::null(),
            /* attrp */ ptr::null(),
            /* argv */ argv.as_ptr(),
            /* envp */ ptr::null(),
        );
        assert_eq!(ret, libc::ENOENT);
    }
}

/// Testing posix_spawnp with path that doesn't exist.
fn test_path_wrong() {
    let path = c"echo432804";
    let a0 = c"echo432804";
    let a1 = c"test_path_wrong";
    let argv: [*mut libc::c_char; 3] =
        [a0.as_ptr() as *mut _, a1.as_ptr() as *mut _, ptr::null_mut()];

    unsafe {
        let ret = libc::posix_spawnp(
            /* pid */ ptr::null_mut(),
            /* path */ path.as_ptr(),
            /* file_actions */ ptr::null(),
            /* attrp */ ptr::null(),
            /* argv */ argv.as_ptr(),
            /* envp */ ptr::null(),
        );
        assert_eq!(ret, libc::ENOENT);
    }
}

fn test_envp_null() {
    let mut child_pid: libc::pid_t = 0;
    let path = PATH;
    let a0 = PATH;
    let a1 = c"test_envp_null";
    let argv: [*mut libc::c_char; 3] =
        [a0.as_ptr() as *mut _, a1.as_ptr() as *mut _, ptr::null_mut()];

    unsafe {
        let ret = libc::posix_spawnp(
            /* pid */ &mut child_pid,
            /* path */ path.as_ptr(),
            /* file_actions */ ptr::null(),
            /* attrp */ ptr::null(),
            /* argv */ argv.as_ptr(),
            /* envp */ ptr::null(),
        );
        assert_eq!(ret, 0);
    }
    assert!(child_pid > 0);
    sleep(Duration::from_millis(100));
}

fn test_envp_empty() {
    let mut child_pid: libc::pid_t = 0;
    let path = PATH;
    let a0 = PATH;
    let a1 = c"test_envp_empty";
    let argv: [*mut libc::c_char; 3] =
        [a0.as_ptr() as *mut _, a1.as_ptr() as *mut _, ptr::null_mut()];
    let envp: [*mut libc::c_char; 1] = [ptr::null_mut()];

    unsafe {
        let ret = libc::posix_spawnp(
            /* pid */ &mut child_pid,
            /* path */ path.as_ptr(),
            /* file_actions */ ptr::null(),
            /* attrp */ ptr::null(),
            /* argv */ argv.as_ptr(),
            /* envp */ envp.as_ptr(),
        );
        assert_eq!(ret, 0);
    }
    assert!(child_pid > 0);
    sleep(Duration::from_millis(100));
}

fn test_file_actions_init_destroy() {
    let mut file_actions = MaybeUninit::<libc::posix_spawn_file_actions_t>::uninit();
    unsafe {
        assert_eq!(libc::posix_spawn_file_actions_init(file_actions.as_mut_ptr()), 0);
        assert_eq!(libc::posix_spawn_file_actions_destroy(file_actions.as_mut_ptr()), 0);
        // It can be initialized again after being destroyed.
        assert_eq!(libc::posix_spawn_file_actions_init(file_actions.as_mut_ptr()), 0);
        assert_eq!(libc::posix_spawn_file_actions_destroy(file_actions.as_mut_ptr()), 0);
    }
}

fn test_attr_init_destroy() {
    let mut attr = MaybeUninit::<libc::posix_spawnattr_t>::uninit();
    unsafe {
        assert_eq!(libc::posix_spawnattr_init(attr.as_mut_ptr()), 0);
        assert_eq!(libc::posix_spawnattr_destroy(attr.as_mut_ptr()), 0);
        // It can be initialized again after being destroyed.
        assert_eq!(libc::posix_spawnattr_init(attr.as_mut_ptr()), 0);
        assert_eq!(libc::posix_spawnattr_destroy(attr.as_mut_ptr()), 0);
    }
}

/// Objects that were initialized but not modified behave like null pointers.
fn test_file_actions_and_attr_unmodified() {
    let mut child_pid: libc::pid_t = 0;
    let path = PATH;
    let a0 = PATH;
    let a1 = c"test_file_actions_and_attr_unmodified";
    let argv: [*mut libc::c_char; 3] =
        [a0.as_ptr() as *mut _, a1.as_ptr() as *mut _, ptr::null_mut()];
    let mut file_actions = MaybeUninit::<libc::posix_spawn_file_actions_t>::uninit();
    let mut attr = MaybeUninit::<libc::posix_spawnattr_t>::uninit();

    unsafe {
        assert_eq!(libc::posix_spawn_file_actions_init(file_actions.as_mut_ptr()), 0);
        assert_eq!(libc::posix_spawnattr_init(attr.as_mut_ptr()), 0);
        let ret = libc::posix_spawnp(
            /* pid */ &mut child_pid,
            /* path */ path.as_ptr(),
            /* file_actions */ file_actions.as_ptr(),
            /* attrp */ attr.as_ptr(),
            /* argv */ argv.as_ptr(),
            /* envp */ ptr::null(),
        );
        assert_eq!(ret, 0);
        assert_eq!(libc::posix_spawn_file_actions_destroy(file_actions.as_mut_ptr()), 0);
        assert_eq!(libc::posix_spawnattr_destroy(attr.as_mut_ptr()), 0);
    }
    assert!(child_pid > 0);
    sleep(Duration::from_millis(100));
}

/// Calling `posix_spawnp` using same flags as `std::process::Command::spawn` uses on Unix.
fn test_attr_setflags() {
    let mut child_pid: libc::pid_t = 0;
    let path = PATH;
    let a0 = PATH;
    let a1 = c"test_attr_setflags";
    let argv: [*mut libc::c_char; 3] =
        [a0.as_ptr() as *mut _, a1.as_ptr() as *mut _, ptr::null_mut()];
    let mut attr = MaybeUninit::<libc::posix_spawnattr_t>::uninit();

    unsafe {
        assert_eq!(libc::posix_spawnattr_init(attr.as_mut_ptr()), 0);
        assert_eq!(libc::posix_spawnattr_setflags(attr.as_mut_ptr(), 0), 0);
        assert_eq!(
            libc::posix_spawnattr_setflags(attr.as_mut_ptr(), libc::POSIX_SPAWN_SETSIGDEF as _),
            0
        );
        let ret = libc::posix_spawnp(
            /* pid */ &mut child_pid,
            /* path */ path.as_ptr(),
            /* file_actions */ ptr::null(),
            /* attrp */ attr.as_ptr(),
            /* argv */ argv.as_ptr(),
            /* envp */ ptr::null(),
        );
        assert_eq!(ret, 0);
        assert_eq!(libc::posix_spawnattr_destroy(attr.as_mut_ptr()), 0);
    }
    assert!(child_pid > 0);
    sleep(Duration::from_millis(100));
}
