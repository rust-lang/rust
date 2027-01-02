//@run-rustfix
#![allow(dead_code)]

fn foo(x: &mut i32) -> &i32 {
    &x
    //~^ ERROR cannot return reference to function parameter `x`
    //~| HELP remove this ref
}

fn bar<'a>(y: &'a mut isize) -> &'a isize {
    &y
    //~^ ERROR cannot return reference to function parameter `y`
    //~| HELP remove this ref
}

fn main() {}
