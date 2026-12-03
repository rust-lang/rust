//@ check-pass
//@ compile-flags: -Zassumptions-on-binders -Znext-solver=globally
// Regression test for #166945: invariant region relate during method
// probing created a legacy constraint, ICE-ing in leak_check.
fn main() {
    let x : &dyn Trait<Marker1> = &();
    let y : &dyn Trait<Marker2> = unsafe{std::mem::transmute(x)};
    y.report()
}
type Marker1 = ();
type Marker2 = fn(&&'static ());
trait Trait<M> { fn report(&self) {} }
impl<M> Trait<M> for () {}
