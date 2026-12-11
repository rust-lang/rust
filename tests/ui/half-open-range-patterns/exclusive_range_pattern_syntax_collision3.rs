fn main() {
    match [5..4, 99..105, 43..44] {
        [..9, 99..100, _] => {},
        //~^ ERROR mismatched types
        //~| ERROR mismatched types
        //~| ERROR mismatched types
        _ => {},
    }
}

//@ reference: patterns.range.type
//@ reference: patterns.slice.restriction
