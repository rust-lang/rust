//@ check-fail
//@ compile-flags: -Znext-solver=globally --crate-type=lib

fn require<'a, T: 'a>() {}

struct Mixed<'b, U>(&'b (), U);

pub fn reject_mixed<'a, 'b, U: 'a>() {
    require::<'a, Mixed<'b, U>>(); //~ ERROR lifetime may not live long enough
}

pub fn accept_mixed<'a, 'b: 'a, U: 'a>() {
    require::<'a, Mixed<'b, U>>();
}
