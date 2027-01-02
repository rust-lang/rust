#![deny(dead_code)]

fn main() {
    ,foo();
    //~^ ERROR: expected expression, found `,`
}

// No dead_code because due to the parse error, we don’t know this isn’t intended to be used.
fn foo() {}
