//@ edition: 2024
//@ run-rustfix
#![allow(dead_code)]
#![allow(unused_variables)]

fn main() {
    let closure = |o: Option<u8>| Some(o as char);
    //~^ ERROR non-primitive cast: `Option<u8>` as `char`
    //~| HELP consider using the `?` operator to propagate the `None` value
    //~| SUGGESTION ?
}

fn free_function(o: Option<u16>) -> Option<u8> {
    Some(o as u8)
    //~^ ERROR non-primitive cast: `Option<u16>` as `u8`
    //~| HELP consider using the `?` operator to propagate the `None` value
    //~| SUGGESTION ?
}

async fn async_fn(o: Option<u16>) -> Option<u8> {
    Some(o as u8)
    //~^ ERROR non-primitive cast: `Option<u16>` as `u8`
    //~| HELP consider using the `?` operator to propagate the `None` value
    //~| SUGGESTION ?
}

struct Foo;

impl Foo {
    fn associated_function(o: Option<usize>) -> Option<*const u8> {
        Some(o as *const u8)
        //~^ ERROR non-primitive cast: `Option<usize>` as `*const u8`
        //~| HELP consider using the `?` operator to propagate the `None` value
        //~| SUGGESTION ?
    }
}
