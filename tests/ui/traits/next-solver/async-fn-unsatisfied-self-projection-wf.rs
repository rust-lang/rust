//@ edition:2024
//@ revisions: current next
//@[current] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver=globally
trait Foo //~ ERROR the trait bound `Self: Mirror` is not satisfied
where
    <Self as Mirror>::Assoc: Clone,
{
    async fn e() {}
    //~^ ERROR the trait bound `Self: Mirror` is not satisfied
    //~| ERROR the trait bound `Self: Mirror` is not satisfied
    //[next]~| ERROR mismatched types
}
trait Mirror {
    type Assoc;
}

fn main() {}
