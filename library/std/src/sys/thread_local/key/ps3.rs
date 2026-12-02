//! Thread Local Storage for PlayStation 3 (CellOS PPU).
//!
//! Each PPU thread stores a pointer to its per-thread TLS table in `r13`
//! (the PowerPC64 ELFv1 thread pointer register, saved and restored by LV2).
//! A 64 KiB LV2 page gives 8191 TLS slots per thread (index 0 is unused).

use core::arch::asm;

use crate::alloc::System;
use crate::ptr;
use crate::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use crate::sync::atomic::{Atomic, AtomicPtr, AtomicUsize};

pub type Key = usize;
pub type Dtor = unsafe extern "C" fn(*mut u8);

const TLS_MEMORY_SIZE: usize = 64 * 1024;
const TLS_SLOTS: usize = TLS_MEMORY_SIZE / size_of::<*mut u8>();

static TLS_KEY_INDEX: Atomic<usize> = AtomicUsize::new(1);
static DTORS: Atomic<*mut Node> = AtomicPtr::new(ptr::null_mut());

#[inline]
fn tls_ptr_addr() -> *mut *mut u8 {
    let tp: *mut *mut u8;
    unsafe {
        asm!("mr {}, 13", out(reg) tp, options(nomem, nostack, preserves_flags));
    }
    tp
}

#[inline]
fn set_tls_ptr_addr(tp: *mut *mut u8) {
    unsafe {
        asm!("mr 13, {}", in(reg) tp, options(nomem, nostack, preserves_flags));
    }
}

#[inline]
fn tls_table() -> *mut *mut u8 {
    let tp = tls_ptr_addr();

    if !tp.is_null() { tp } else { tls_table_slow() }
}

#[cold]
fn tls_table_slow() -> *mut *mut u8 {
    let mut addr: u32 = 0;
    let ret = unsafe {
        ps3_sys::raw::sys_memory_allocate(
            TLS_MEMORY_SIZE as u32,
            ps3_sys::raw::SYS_MEMORY_PAGE_SIZE_64K,
            &mut addr,
        )
    };

    if ret != ps3_sys::error::CELL_OK || addr == 0 {
        rtabort!("Unable to allocate memory for thread local storage");
    }

    let tp = ptr::with_exposed_provenance_mut(addr as usize);
    set_tls_ptr_addr(tp);
    tp
}

#[inline]
pub fn create(dtor: Option<Dtor>) -> Key {
    let key = TLS_KEY_INDEX.fetch_add(1, Relaxed);
    rtassert!(key >= 1 && key < TLS_SLOTS);

    if let Some(f) = dtor {
        unsafe { register_dtor(key, f) };
    }
    key
}

#[inline]
pub unsafe fn set(key: Key, value: *mut u8) {
    rtassert!(key >= 1 && key < TLS_SLOTS);

    let tp = tls_table();
    unsafe { tp.add(key).write(value) }
}

#[inline]
pub unsafe fn get(key: Key) -> *mut u8 {
    rtassert!(key >= 1 && key < TLS_SLOTS);

    let tp = tls_table();
    unsafe { tp.add(key).read() }
}

#[inline]
pub unsafe fn destroy(_key: Key) {
    // Keys are leaked for the lifetime of the process.
}

struct Node {
    dtor: Dtor,
    key: Key,
    next: *mut Node,
}

unsafe fn register_dtor(key: Key, dtor: Dtor) {
    // Use the System allocator to avoid re-entering a custom global allocator that uses TLS.
    let node = Box::into_raw_with_allocator(Box::new_in(
        Node { key, dtor, next: ptr::null_mut() },
        System,
    ))
    .0;
    let mut head = DTORS.load(Acquire);

    loop {
        unsafe {
            (*node).next = head;
        }
        match DTORS.compare_exchange(head, node, Release, Acquire) {
            Ok(_) => return,
            Err(cur) => head = cur,
        }
    }
}

#[allow(dead_code)]
pub unsafe fn destroy_tls() {
    let tp = tls_ptr_addr();
    if tp.is_null() {
        return;
    }

    unsafe { run_dtors() };

    set_tls_ptr_addr(ptr::null_mut());
    let ret = unsafe { ps3_sys::raw::sys_memory_free(tp.addr() as u32) };
    rtassert!(ret == ps3_sys::error::CELL_OK);
}

#[inline(never)]
unsafe fn run_dtors() {
    let mut any_run = true;
    for _ in 0..5 {
        if !any_run {
            break;
        }
        any_run = false;
        let mut cur = DTORS.load(Acquire);
        while !cur.is_null() {
            let ptr = unsafe { get((*cur).key) };
            if !ptr.is_null() {
                unsafe { set((*cur).key, ptr::null_mut()) };
                unsafe { ((*cur).dtor)(ptr) };
                any_run = true;
            }
            unsafe { cur = (*cur).next };
        }
    }

    crate::rt::thread_cleanup();
}
