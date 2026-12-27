//@ check-pass

#![feature(reborrow)]

use std::marker::{CoerceShared, Reborrow};

#[derive(Reborrow, CoerceShared)]
#[coerce_shared(Shared<'a, 'b>)]
union Exclusive<'a, 'b> {
    first: &'a mut u32,
    second: &'b mut u16,
}

#[derive(Clone, Copy)]
union Shared<'a, 'b> {
    first: &'a u32,
    second: &'b u16,
}

fn exclusive(_: Exclusive<'_, '_>) {}
fn shared(_: Shared<'_, '_>) {}

fn main() {
    let x = Exclusive { first: &mut 1 };
    exclusive(x);
    exclusive(x);
    shared(x);
    shared(x);
}
