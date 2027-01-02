//@ compile-flags: -Z public-api-hash

#![crate_name = "transitive_dep"]
#![crate_type = "rlib"]

#[cfg(any(bpass1, bfail2))]
pub fn print() {
    println!("5");
}

#[cfg(any(bpass3))]
pub fn print() {
    println!("5");
}

#[cfg(any(bfail2))]
pub fn print2() {
    println!("5");
}
