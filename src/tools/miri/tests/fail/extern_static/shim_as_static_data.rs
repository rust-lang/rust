//@ignore-target: windows # `accept` is not available on Windows

// `accept` is a shimmed libc function.
// Defining another extern symbol with the same name and treating
// it as data via `extern static` is UB.

//@revisions: with_data_defn without_data_defn

#[cfg(with_data_defn)]
mod foo {
    #[unsafe(no_mangle)]
    pub static accept: i32 = 10;
}

unsafe extern "C" {
    static accept: i32;
}

fn main() {
    let _x = unsafe {
        accept + 5
        //~[with_data_defn]^ ERROR: clashes with a built-in shim
        //~[without_data_defn]| ERROR: attempting to use shimmed function `accept` as data
    };
}
