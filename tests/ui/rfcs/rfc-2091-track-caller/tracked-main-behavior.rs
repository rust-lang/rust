//@ run-pass

use std::cell::Cell;
use std::panic::Location;

thread_local! {
    static FIRST_CALL: Cell<bool> = const { Cell::new(true) };
    static DEF_LINE: Cell<u32> = const { Cell::new(u32::MAX) };
    static CALL_LINE: Cell<u32> = const { Cell::new(u32::MAX) };
}

#[track_caller]
fn main() {
    DEF_LINE.set(line!() - 1); // line of `fn main`
    check_location(Location::caller());
}

fn check_location(loc: &Location) {
    if FIRST_CALL.replace(false) {
        assert_eq!(loc.line(), DEF_LINE.get(), "call shims report location as fn definition");

        CALL_LINE.set(line!() + 1); // line of `main()`
        main(); // `FIRST_CALL` prevents this from recursing infinitely
    } else {
        assert_eq!(loc.line(), CALL_LINE.get(), "track_caller should just work on regular call");
    }
}
