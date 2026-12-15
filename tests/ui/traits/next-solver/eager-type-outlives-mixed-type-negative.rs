//@ compile-flags: -Znext-solver=globally --crate-type=lib -Zdeduplicate-diagnostics=yes
//@ check-fail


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
{}

struct Leaf<T>(T);

impl<'a, T> Store<'a> for Leaf<T> {
    type Item = (&'a (), T);
}

type Deep<T> = Wrap<Wrap<Wrap<Leaf<T>>>>;

pub fn run<T>() {
    check::<Deep<T>>();
    //~^ ERROR `T` does not live long enough
    //~| ERROR `T` does not live long enough
}
