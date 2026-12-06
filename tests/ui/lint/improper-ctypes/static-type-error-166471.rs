//! This test checks if the lint gets suppressed when the foreign static type is ill-formed instead
//! of crashing the compiler. It also shouldn't fire since there is already a type error.
//!
//! Regression test for https://github.com/rust-lang/rust/issues/166471.

#![deny(improper_ctypes)]

trait Trait {
    type Assoc;
}

impl Trait for u8 {
    type Assoc = i8;
}

struct Struct<T: Trait> {
    member: T::Assoc,
}

unsafe extern "C" {
    static VAR: Struct<
        [(); const {
            let _: u8 = loop {};
            //~^ ERROR constant evaluation is taking a long time
            1
        }],
    >;
}

fn main() {}
