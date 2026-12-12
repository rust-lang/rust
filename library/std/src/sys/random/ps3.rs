const RNG_ID_USER: u64 = 2;

pub fn fill_bytes(bytes: &mut [u8]) {
    for chunk in bytes.chunks_mut(ps3_sys::SYS_SS_RANDOM_NUMBER_MAX_SIZE) {
        loop {
            let ret = unsafe {
                ps3_sys::sys_ss_random_number_generator(
                    RNG_ID_USER,
                    chunk.as_mut_ptr().cast(),
                    chunk.len() as u64,
                )
            };
            if ret == ps3_sys::error::CELL_OK {
                break;
            }
            if ret == ps3_sys::error::CELL_EAGAIN {
                unsafe {
                    ps3_sys::raw::sys_ppu_thread_yield();
                }
                continue;
            }
            panic!("sys_ss_random_number_generator failed: {:#010x}", ret as u32);
        }
    }
}
