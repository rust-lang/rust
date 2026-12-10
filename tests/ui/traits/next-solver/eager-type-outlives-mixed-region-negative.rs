//@ compile-flags: -Znext-solver=globally --crate-type=lib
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

struct Leaf<'env>(&'env ());

impl<'a, 'env> Store<'a> for Leaf<'env> {
    type Item = (&'a (), &'env ());
}

type Deep<'env> = Wrap<Wrap<Wrap<Leaf<'env>>>>;

pub fn run<'env>() {
    check::<Deep<'env>>();
    //~^ ERROR lifetime may not live long enough
}
