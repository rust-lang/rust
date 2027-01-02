//@ compile-flags:-C panic=abort
//@ only-x86_64

#![no_std]
#![no_main]

use core::panic::PanicInfo;

#[panic_handler]
#[target_feature(enable = "avx2")]
//~^ ERROR `#[::core::panicking::panic_handler]` is not allowed to have `#[target_feature]`
fn panic(info: &PanicInfo) -> ! {
    //~^ ERROR function `panic` has a type that is incompatible with the declaration of `#[panic_handler]`
    unimplemented!();
}

//@ reference: attributes.codegen.target_feature.allowed-positions
