use std::mem::MaybeUninit;

/// Mixing different pointers with the same provenance still does not produce a valid pointer.
fn main() {
    let a = [1u8, 2];
    let p = &raw const a as *const u8; // &a[0]
    let q = p.wrapping_add(1); // &a[1], same provenance (alloc + tag)
    let mut buf = p;
    unsafe {
        // overwrite the highest 2 bytes of `buf` with the highest 2 bytes of `q`
        let offset =
            if cfg!(target_endian = "little") { std::mem::size_of::<*const ()>() - 2 } else { 0 };
        let src = (&raw const q as *const u8).add(offset).cast::<MaybeUninit<i16>>();
        let dst = (&raw mut buf as *mut u8).add(offset).cast::<MaybeUninit<i16>>();
        dst.write(src.read());
        // Now try to use that pointer.
        assert_eq!(buf.addr(), p.addr()); // address == p (the highest 2 bytes are equal)
        let _val = *buf;
        //~^ERROR: no provenance
    }
}
