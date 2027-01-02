#![crate_type = "rlib"]
#![feature(lang_items)]
#![feature(panic_unwind)]
#![feature(rustc_attrs)]
#![no_std]

extern crate panic_unwind;

#[panic_handler]
pub fn panic_handler(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[rustc_std_internal_symbol]
fn __rust_drop_panic() -> ! {
    loop {}
}

#[rustc_std_internal_symbol]
fn __rust_foreign_exception() -> ! {
    loop {}
}

#[rustc_std_internal_symbol]
fn __rust_cross_instance_exception() -> ! {
    loop {}
}
