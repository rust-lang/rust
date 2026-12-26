//@ check-pass
//@ compile-flags: -Znext-solver=globally

// Regression test for #165867. Each `Wrap` used to double the size of the type outlives
// constraints returned by nested goals, e.g. `(&'!a (), &'!a ()): '!a`. We now decompose
// them inside of the solver, so that trivially true and duplicate constraints go away.

#![crate_type = "lib"]

trait Check<'a> {}
impl<'a, T: 'a> Check<'a> for T {}

trait Store<'a> {
    type Item;
}

struct Wrap<T>(T);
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
{
}

struct Leaf;
impl<'a> Store<'a> for Leaf {
    type Item = (&'static (), &'a ());
}

type Wrap4<T> = Wrap<Wrap<Wrap<Wrap<T>>>>;
type Wrap16<T> = Wrap4<Wrap4<Wrap4<Wrap4<T>>>>;

pub fn test() {
    check::<Wrap16<Leaf>>();
}
