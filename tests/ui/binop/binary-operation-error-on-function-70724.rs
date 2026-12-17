// https://github.com/rust-lang/rust/issues/70724
fn a() -> i32 {
    3
}

pub fn main() {
    assert_eq!(a, 0);
    //~^ ERROR cannot compare
    //~| ERROR mismatched types
    //~| ERROR doesn't implement
}
