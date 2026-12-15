pub fn fill_bytes(bytes: &mut [u8]) {
    unsafe {
        libc::qsee_prng_getdata(bytes.as_mut_ptr().cast(), bytes.len().try_into().unwrap());
    }
}
