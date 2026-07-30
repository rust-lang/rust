//! Test diagnostics for malformed invocations of `scope!` and `extend!`

#![feature(temporary_rescoping)]

use std::temporary_rescoping::{scope, extend};

fn main() {
    scope!();  //~ ERROR: expected a label, found `)`
    extend!(); //~ ERROR: expected a label, found `)`
    scope!(a => ());  //~ ERROR: expected a label, found `a`
    extend!(a => ()); //~ ERROR: expected a label, found `a`
    scope!('a => ());  //~ ERROR: use of undeclared label `'a`
    extend!('a => ()); //~ ERROR: use of undeclared label `'a`
    'a: {
        scope!('a);  //~ ERROR: expected `=>`, found `)`
        extend!('a); //~ ERROR: expected `=>`, found `)`
        scope!('a =>);  //~ ERROR: expected expression, found `)`
        extend!('a =>); //~ ERROR: expected expression, found `)`
    }
}
