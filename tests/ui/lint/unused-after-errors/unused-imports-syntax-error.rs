#![deny(unused_imports)]

use std::borrow::Cow;
//~^ ERROR: unused import

// Make sure that there aren’t false positive `expect` failures.
#[expect(unused_imports)]
use std::collections::VecDeque;

fn main() {
    let string = ,Cow::from("hello");
    //~^ ERROR: expected expression, found `,`
}
