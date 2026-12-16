//! Regression test for <https://github.com/rust-lang/rust/issues/72323>.
//@ run-rustfix

fn main() {
    let iter = vec![4, 2, 3, 1, 0, 0, 42].into_iter();
    let _nums: Vec<i32> = {
        let mut v = iter.collect();
        //~^ ERROR type annotations needed
        v.sort();
        v
    };
}
