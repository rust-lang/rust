pub fn getpid() -> u32 {
    unsafe { ps3_sys::raw::sys_process_getpid() }
}
