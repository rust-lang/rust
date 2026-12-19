//! Regression test for <https://github.com/rust-lang/rust/issues/86562>.
//@ run-rustfix
#![allow(dead_code)]

fn groups() -> Vec<Vec<usize>> {
    let mut groups = Vec::new();
    //~^ ERROR type annotations needed
    for g in &mut groups {
        let _: usize = g[0];
    }
    groups.push(vec![0]);
    groups
}

fn main() {}
