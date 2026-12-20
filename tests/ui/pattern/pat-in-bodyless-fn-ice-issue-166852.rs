//@ edition:2024
// other than the code from issue #166852, in 2024 edition the bodyless trait function also ICEed
// as the external function.
// guard patterns like const {} in external functions and bodyless trait functions should emit
// clear error rather than ICEing
#![feature(guard_patterns)]
unsafe extern "C" {
    fn f((_ if const {}): u8, y: u16) -> (); //~ ERROR patterns aren't allowed in foreign function
//declarations
}

trait Tr {
    fn f((_ if || true): u8, y: u16) -> ();  //~ ERROR patterns aren't allowed in functions without
    //bodies
}

fn main() {}
