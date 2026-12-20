// `ptr::sub` is not an intrinsic but we still want all its UB to be language UB.
fn main() {
    let a = [10u8, 20, 30];
    let _ptr = unsafe { a.as_ptr().sub(usize::MAX) };
    //~^ERROR: Undefined Behavior
}
