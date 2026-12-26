//! Regression test for <https://github.com/rust-lang/rust/issues/159486>.
//! Indexing into the `()` result of a method that modifies its receiver in-place
//! points at the method call, and does not give the help for tuples.

fn main() {
    let mut values = vec![3, 1, 2];
    let sorted = values.sort();
    let _ = sorted[0];
    //~^ ERROR cannot index into a value of type `()`
    let _ = values.sort()[0];
    //~^ ERROR cannot index into a value of type `()`

    // FIXME(#159486): these cases do not point at the method call yet.
    let assigned;
    assigned = values.sort();
    let _ = assigned[0];
    //~^ ERROR cannot index into a value of type `()`
    let _ = values.sort() + 1;
    //~^ ERROR cannot add `{integer}` to `()`
    let _ = -values.sort();
    //~^ ERROR cannot apply unary operator `-` to type `()`
}
