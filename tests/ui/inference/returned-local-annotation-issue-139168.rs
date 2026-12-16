//! Regression test for <https://github.com/rust-lang/rust/issues/139168>.
//@ run-rustfix
// Use the return type to suggest an annotation without changing inference.
#![allow(dead_code)]

use std::collections::BTreeMap;

#[derive(Default)]
struct Something { value: i32 }

impl Something {
    fn new() -> Self {
        let mut something = des();
        //~^ ERROR type annotations needed
        something.value = 100;
        something
    }
}

fn des<T: Default>() -> T { T::default() }

fn map() -> BTreeMap<i32, Vec<i32>> {
    let mut result = BTreeMap::new();
    //~^ ERROR type annotations needed
    result.entry(1).or_default().push(1);
    result
}

fn early_return() -> Something {
    let mut value = Default::default();
    //~^ ERROR type annotations needed
    value.value = 1;
    return value;
}

fn tuple_return() -> (Something, i32) {
    let mut value = Default::default();
    //~^ ERROR type annotations needed
    value.value = 1;
    (value, 100)
}

fn generic<T>() -> Vec<T> {
    let mut values = Default::default();
    //~^ ERROR type annotations needed
    values.clear();
    values
}

fn main() {}
