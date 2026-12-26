// Reject the drop of e after the A arm. partial_init_locals code must not alter this when off.

#![feature(const_precise_live_drops)]
#![crate_type = "lib"]

pub enum E {
    A(u8),
    B(String, String),
}

pub const fn f(e: E) -> u8 {
    //~^ ERROR destructor of `E` cannot be evaluated at compile-time
    match e {
        E::A(x) => x,
        E::B(s, _) => {
            core::mem::forget(s);
            loop {}
        }
    }
}
