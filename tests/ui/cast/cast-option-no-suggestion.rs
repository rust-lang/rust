#![allow(dead_code)]
#![allow(unused_variables)]

fn main() {}

fn not_an_option(o: Option<u16>) -> u8 {
    o as u8
    //~^ ERROR non-primitive cast: `Option<u16>` as `u8`
}

const fn const_fn(o: Option<u16>) -> Option<u8> {
    // Try expression is unstable in const contexts.
    Some(o as u8)
    //~^ ERROR non-primitive cast: `Option<u16>` as `u8`
}
