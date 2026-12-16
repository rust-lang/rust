//@ignore-target: windows # `environ` is not available on Windows

// `environ` is an extern static containing data.
// Defining another extern symbol with the same name and invoking it is UB.

mod foo {
    #[unsafe(no_mangle)]
    extern "C" fn environ() {
        println!("{}", 5);
    }
}

unsafe extern "C" {
    fn environ();
}

fn main() {
    unsafe {
        environ() //~ ERROR: attempting to invoke the shimmed global variable
    };
}
