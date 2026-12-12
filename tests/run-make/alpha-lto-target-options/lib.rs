#![no_std]

#[unsafe(no_mangle)]
pub extern "C" fn alpha_add_bits(x: f64, y: f64) -> u64 {
    (x + y).to_bits()
}

#[unsafe(no_mangle)]
pub extern "C" fn store_byte(p: &mut u8, v: u8) {
    *p = v;
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}
