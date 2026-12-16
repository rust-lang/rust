//@ignore-target: windows # `accept` is not available on Windows

// `accept` is a shimmed libc function.
// Defining another extern symbol with the same name and treating
// it as data via `extern static` is UB.

mod foo {
    #[unsafe(no_mangle)]
    pub static accept: i32 = 10;
}

unsafe extern "C" {
    static accept: i32;
}

fn main() {
    let _x = unsafe {
        accept + 5 //~ ERROR: attempting to use shimmed function
    };
}
