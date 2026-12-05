#[expect(dead_code)]
#[path = "../unsupported/common.rs"]
mod unsupported_common;

pub use unsupported_common::{cleanup, unsupported, unsupported_err};

// SAFETY: must be called only once during runtime initialization.
pub unsafe fn init(argc: isize, argv: *const *const u8, _sigpipe: u8) {
    unsafe {
        crate::sys::args::init(argc, argv);
    }
}

// Default CellOS process and PRX parameter headers. Marked `.weak` so an SDK
// crate (such as `ps3` with a custom `sprx.toml`) can override them with
// strong definitions.
#[cfg(not(test))]
core::arch::global_asm!(
    r#"
    .section ".sys_proc_param","aR"
    .align 3
    .weak sys_process_param
sys_process_param:
    .long 0x00000020
    .long 0x13bcc5f6
    .long 0x00009000
    .long 0x00192001
    .long 1001
    .long 0x00100000
    .long 0x00100000
    .long 0x00000000

    .section ".sys_proc_prx_param","aR"
    .align 2
    .weak sys_proc_prx_param
sys_proc_prx_param:
    .long 0x00000028
    .long 0x1b434cec
    .long 0x00000002
    .long 0x00000000
    .long 0x00000000
    .long 0x00000000
    .long 0x00000000
    .long 0x00000000
    .short 0x0101
    .short 0x0000
    .long 0x00000000
    "#
);

#[cfg(not(test))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn _start(argc: isize, argv: *const *const u8, envp: *const *const u8) -> ! {
    unsafe extern "C" {
        fn main(argc: crate::ffi::c_int, argv: *const *const u8) -> crate::ffi::c_int;
    }

    // Initialize the PPU thread pointer (r13) to null so std's TLS table
    // lazily allocates on first use.
    unsafe {
        core::arch::asm!("li 13, 0", options(nomem, nostack, preserves_flags));
        crate::sys::env::init_envp(envp);
    }

    let code = unsafe { main(argc as crate::ffi::c_int, argv) };
    ps3_sys::sys_process_exit(code as i32)
}

pub fn abort_internal() -> ! {
    ps3_sys::sys_process_exit(1)
}
