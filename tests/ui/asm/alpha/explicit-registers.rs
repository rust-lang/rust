//@ only-alpha
//@ revisions: valid reserved
//@[valid] check-pass
//@[reserved] check-fail

#![no_std]
#![crate_type = "lib"]
#![feature(asm_experimental_arch)]

use core::arch::asm;

pub fn check_names() {
    unsafe {
        asm!("", lateout("a0") _);
        #[cfg(reserved)]
        {
            asm!("", lateout("fp") _);
            //[reserved]~^ ERROR invalid register
            asm!("", lateout("$15") _);
            //[reserved]~^ ERROR invalid register
            asm!("", lateout("s6") _);
            //[reserved]~^ ERROR invalid register
            asm!("", lateout("$f31") _);
            //[reserved]~^ ERROR invalid register
            asm!("", lateout("f31") _);
            //[reserved]~^ ERROR invalid register
        }
    }
}
