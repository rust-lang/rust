#[link(name = "answer", kind = "static")]
unsafe extern "C" {
    pub fn answer() -> i32;
}
