#![allow(dead_code)]
#![allow(unused_variables)]

fn main() {
    // `?` would cause E0282.
    let closure = |r: Result<u8, ()>| Ok(r as char);
    //~^ ERROR non-primitive cast: `Result<u8, ()>` as `char`
}

fn mismatched_err(r: Result<u16, ()>) -> Result<u8, String> {
    Ok(r as u8)
    //~^ ERROR non-primitive cast: `Result<u16, ()>` as `u8`
}

fn not_a_result(r: Result<u16, ()>) -> u8 {
    r as u8
    //~^ ERROR non-primitive cast: `Result<u16, ()>` as `u8`
}

const fn const_fn(r: Result<u16, ()>) -> Result<u8, ()> {
    // Try expression is unstable in const contexts.
    Ok(r as u8)
    //~^ ERROR non-primitive cast: `Result<u16, ()>` as `u8`
}
