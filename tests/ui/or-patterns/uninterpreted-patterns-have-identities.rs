//@ check-pass
#![deny(unreachable_patterns)]
const NIL: *const u8 = std::ptr::null();

fn main() {
    let x = (true, NIL);
    match x {
        (true | true, NIL) => (),
        _ => (),
    }
}
