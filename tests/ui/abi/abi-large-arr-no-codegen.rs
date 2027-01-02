/* Test for https://github.com/rust-lang/rust/issues/149156.
 * Previously trying to use an array that was too large for
 *  the system architecture would cause a crash if you were
 * not generating code (-Zno-codegen). This test ensures
 * that an appropriate error message is thrown instead
 * of a crash, verifying the fix. */
//@ compile-flags: -Zno-codegen
//@ build-fail
#![crate_type = "lib"]
pub struct Struct([u8; usize::MAX]);
pub fn function(value: Struct) -> u8 {
    //~^ ERROR values of the type `[u8; usize::MAX]` are too big for the target architecture
    value.0[0]
}
