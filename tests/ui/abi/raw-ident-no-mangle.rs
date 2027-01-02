//@ check-pass
//@ edition: 2024

#[unsafe(no_mangle)]
pub extern "C" fn r#crate() {}

unsafe extern "C" {
    #[link_name = "crate"]
    fn call_crate();
}

fn main() {
    unsafe {
        call_crate();
    }
}
