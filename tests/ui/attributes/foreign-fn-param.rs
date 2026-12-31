//@ run-pass
// Regression test for https://github.com/rust-lang/rust/issues/168298
// Checks that the attributes of the foreign fn are not overridden by param attrs

mod ffi {
    unsafe extern "C" {
        #[link_name = "actual"]
        pub fn declared(#[cfg(true)] arg: i32);
    }
}

#[unsafe(no_mangle)]
extern "C" fn actual(_: i32) {}

fn main() {
    unsafe { ffi::declared(0) }
}
