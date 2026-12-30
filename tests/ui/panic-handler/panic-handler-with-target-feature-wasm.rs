//@ only-wasm32
//@ check-pass

#![no_std]
#![no_main]

use core::panic::PanicInfo;

#[panic_handler]
#[target_feature(enable = "bulk-memory")]
//~^ WARN `#[target_feature]` cannot be applied to a `#[panic_handler]` function
//~| WARN this was previously accepted by the compiler but is being phased out
fn panic(info: &PanicInfo) -> ! {
    unimplemented!();
}
