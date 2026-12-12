#[cfg(any(bpass1))]
pub(super) fn print() {
    println!("a");
}

#[cfg(any(bfail2, bpass3))]
pub(super) fn print() {
    println!("b");
}
