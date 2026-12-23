//@ compile-flags: -Zassumptions-on-binders=constraints -Znext-solver=globally
//@ check-pass

// We used to use `make_eqregions` under abby to unify regions.
// That function also added old constraints which was not expected and caused
// ICE previously.

fn main() {
    let x: &dyn Trait<Marker1> = &();
    let y: &dyn Trait<Marker2> = unsafe { std::mem::transmute(x) };
    y.report()
}
type Marker1 = ();
type Marker2 = fn(&&'static ());
trait Trait<M> {
    fn report(&self) {}
}
impl<M> Trait<M> for () {}
