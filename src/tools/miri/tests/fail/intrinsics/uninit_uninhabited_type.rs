#[expect(deprecated, invalid_value)]
fn main() {
    let _ = unsafe { std::mem::uninitialized::<!>() }; //~ERROR: constructing invalid value
}
