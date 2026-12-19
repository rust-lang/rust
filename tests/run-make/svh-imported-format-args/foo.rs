pub fn panic_case(x: u32) {
    dep::panic_with_value!(x);
}

pub fn capture_case(x: f64) -> String {
    dep::format_with_capture!(x)
}
