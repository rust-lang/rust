#![deny(unused_imports)]

// No unused_imports because due to the parse error, we don’t know this isn’t intended to be used.
use std::borrow::Cow;

// Make sure that there aren’t false positive `expect` failures.
#[expect(unused_imports)]
use std::collections::VecDeque;

fn main() {
    let string = ,Cow::from("hello");
    //~^ ERROR: expected expression, found `,`
}
