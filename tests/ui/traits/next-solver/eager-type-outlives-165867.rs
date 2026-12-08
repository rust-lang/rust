//@ check-pass
//@ compile-flags: -Znext-solver=globally --crate-type=lib


trait Check<'a> {}
impl<'a, T: 'a> Check<'a> for T {}
trait Store<'a> { type Item; }
struct Leaf;
struct Wrap<T>(T);
impl<'a> Store<'a> for Leaf { type Item = &'a (); }
impl<'a, T> Store<'a> for Wrap<T>
where
    T: Store<'a>,
    for<'b> T: Store<'b>,
    for<'b> <T as Store<'b>>::Item: 'b,
{
    type Item = (&'a (), <T as Store<'a>>::Item);
}
fn check<T>()
where
    for<'a> T: Store<'a>,
    for<'a> <T as Store<'a>>::Item: Check<'a>,
{}
type Deep = Wrap<Wrap<Wrap<Wrap<Wrap<Wrap<Wrap<Wrap<Wrap<Wrap<Leaf>>>>>>>>>>;
struct MixedLeaf;

impl<'a> Store<'a> for MixedLeaf {
    type Item = (&'static (), &'a ());
}

type MixedDeep =
    Wrap<Wrap<Wrap<Wrap<Wrap<Wrap<Wrap<
        Wrap<Wrap<Wrap<Wrap<Wrap<Wrap<Wrap<MixedLeaf>>>>>>>>>>>>>>;

pub fn run() {
    check::<Deep>();
    check::<MixedDeep>();
}
