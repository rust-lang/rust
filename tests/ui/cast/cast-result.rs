//@ edition: 2024
//@ run-rustfix
#![allow(dead_code)]
#![allow(unused_variables)]

fn main() {
    let closure = |r: Result<u8, ()>| Ok::<_, ()>(r as char);
    //~^ ERROR non-primitive cast: `Result<u8, ()>` as `char`
    //~| HELP consider using the `?` operator to propagate the `Err` value
    //~| SUGGESTION ?
}

fn free_function(r: Result<u16, ()>) -> Result<u8, ()> {
    Ok(r as u8)
    //~^ ERROR non-primitive cast: `Result<u16, ()>` as `u8`
    //~| HELP consider using the `?` operator to propagate the `Err` value
    //~| SUGGESTION ?
}

async fn async_fn(r: Result<u16, ()>) -> Result<u8, ()> {
    Ok(r as u8)
    //~^ ERROR non-primitive cast: `Result<u16, ()>` as `u8`
    //~| HELP consider using the `?` operator to propagate the `Err` value
    //~| SUGGESTION ?
}

struct Foo;

impl Foo {
    fn associated_function(r: Result<usize, ()>) -> Result<*const u8, ()> {
        Ok(r as *const u8)
        //~^ ERROR non-primitive cast: `Result<usize, ()>` as `*const u8`
        //~| HELP consider using the `?` operator to propagate the `Err` value
        //~| SUGGESTION ?
    }
}
