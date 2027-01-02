#[link(name = "extra", kind = "static")]
unsafe extern "C" {
    pub fn extra() -> i32;
}
