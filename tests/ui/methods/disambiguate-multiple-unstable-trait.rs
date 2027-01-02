#![feature(rustc_attrs)]
#![feature(staged_api)]
#![stable(feature = "qwer", since = "1.20")]

use std::range::Range;
#[unstable(feature = "asdf", issue = "1")] //~ NOTE: item is marked as `unstable` here
trait T1 {
    fn foo(&self) {} //~ NOTE: candidate #1
    //~^ NOTE: the associated item is provided by the trait here
}
impl<I> T1 for Range<I> {} //~ NOTE: the trait is implemented for the type here
trait T2 {
    #[unstable(feature = "asdf", issue = "1")] //~ NOTE: item is marked as `unstable` here
    fn foo(&self) {} //~ NOTE: candidate #2
    //~^ NOTE: the associated item is provided by the trait here
}
impl<I> T2 for Range<I> {} //~ NOTE: the trait is implemented for the type here
#[unstable(feature = "asdf", issue = "1")] //~ NOTE: item is marked as `unstable` here
trait T3 {
    fn foo(&self) {} //~ NOTE: candidate #3
    //~^ NOTE: the associated item is provided by the trait here
}
impl<I> T3 for Range<I> {} //~ NOTE: the trait is implemented for the type here
trait T4 {
    fn foo(&self) {} //~ NOTE: candidate #4
    //~^ NOTE: the associated item is provided by the trait here
}
impl<I> T4 for Range<I> {} //~ NOTE: the trait is implemented for the type here
trait T5 {
    #[unstable(feature = "asdf", issue = "1")] // FIXME: point at this
    fn foo(&self);
}
impl<I> T5 for Range<I> {
    fn foo(&self) {} //~ NOTE: candidate #5
}

fn foo(range: Range<usize>) {
    range.foo(); //~ ERROR: multiple applicable items in scope
    //~^ NOTE: multiple `foo` found
}

fn main() {}
