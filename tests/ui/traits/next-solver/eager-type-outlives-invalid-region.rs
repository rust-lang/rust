//@ check-fail
//@ compile-flags: -Znext-solver=globally --crate-type=lib

fn require<'a, T: 'a>() {}

pub fn reject_region<'a, 'b>() {
    require::<'a, &'b ()>(); //~ ERROR lifetime may not live long enough
}

pub fn accept_region<'a, 'b: 'a>() {
    require::<'a, &'b ()>();
}
