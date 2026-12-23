//@ compile-flags: --dap
// An error inside std must not attach std's locals to the displayed user frame.
#![allow(invalid_null_arguments)]
fn main() {
    unsafe {
        let _ = std::ptr::read(std::ptr::null::<u8>());
    }
}
