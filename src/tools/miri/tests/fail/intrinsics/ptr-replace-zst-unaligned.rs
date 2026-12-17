// `ptr::replace` is not an intrinsic but we still want all its UB to be language UB.
fn main() {
    let x = [0u32; 2];
    let p = (x.as_ptr() as *const u8).wrapping_add(1) as *mut [u32; 0];
    let [] = unsafe { std::ptr::replace(p, []) };
    //~^ERROR: alignment 4 is required
}
