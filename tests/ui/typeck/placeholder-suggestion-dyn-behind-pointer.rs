//@ run-rustfix
// Regression test for #168157. A suggested type with a `dyn` of several bounds
// behind a reference or raw pointer must keep its parentheses.
#![allow(dead_code)]

fn shared(f: &(dyn Fn(u8) -> u8 + Send)) -> _ {
    //~^ ERROR the placeholder `_` is not allowed within types on item signatures for return types
    f
}

fn unique(f: &mut (dyn Fn(u8) -> u8 + Send)) -> _ {
    //~^ ERROR the placeholder `_` is not allowed within types on item signatures for return types
    f
}

fn raw(p: *const (dyn Fn(u8) -> u8 + Send)) -> _ {
    //~^ ERROR the placeholder `_` is not allowed within types on item signatures for return types
    p
}

fn auto_traits_only(x: &(dyn Send + Sync)) -> _ {
    //~^ ERROR the placeholder `_` is not allowed within types on item signatures for return types
    x
}

// A single bound needs no parentheses.
fn single_bound(x: &dyn Send) -> _ {
    //~^ ERROR the placeholder `_` is not allowed within types on item signatures for return types
    x
}

fn id(x: u8) -> u8 {
    x
}

static F: _ = &id as &(dyn Fn(u8) -> u8 + Sync);
//~^ ERROR the placeholder `_` is not allowed within types on item signatures for static variables

fn main() {}
