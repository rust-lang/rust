#![crate_type = "rlib"]

#[inline(never)]
pub fn value() -> u32 {
    if cfg!(changed) { std::hint::black_box(2) } else { std::hint::black_box(1) }
}
