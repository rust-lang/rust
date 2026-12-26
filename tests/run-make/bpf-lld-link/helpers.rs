#![feature(no_core)]
#![no_core]
#![no_std]
#![crate_type = "rlib"]

extern crate minicore;

/// Defined here and used by `prog.rs`, so the merged object must carry
/// exactly one BTF `STRUCT` for it.
#[repr(C)]
pub struct Event {
    pub pid: u32,
    pub len: u64,
}

/// Called from both BPF programs. Kept out of line so that it shows up as
/// its own BTF `FUNC`.
#[inline(never)]
pub fn used_helper(ev: *mut Event, pid: u32) -> u32 {
    unsafe {
        (*ev).pid = pid;
    }
    2
}

/// Never called. LTO should internalize and drop it, so neither its symbol
/// nor a BTF `FUNC` for it may appear in the output.
#[inline(never)]
pub fn unused_helper(ev: *mut Event) -> u64 {
    unsafe { (*ev).len }
}

/// Exported, so it stays global although no program calls it.
#[unsafe(no_mangle)]
pub extern "C" fn global_helper(ev: *mut Event) -> u32 {
    unsafe { (*ev).pid }
}
