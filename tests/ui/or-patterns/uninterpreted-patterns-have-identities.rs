#![deny(unreachable_patterns)]
const NIL: *const u8 = std::ptr::null();

fn main() {
    let x = (true, NIL);
    match x {
        (
            true // no error here
            | true, //~ ERROR unreachable
            NIL,
        ) => (),
        _ => (),
    }
}
