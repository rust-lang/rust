//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver

// Regression test for #168331

trait Assoc<'a> {
    type Out: 'a;
    fn wrap(s: &'a str) -> Self::Out;
    fn unwrap(o: Self::Out) -> &'a str;
}

struct Id;

impl<'a> Assoc<'a> for Id {
    type Out = &'a str;
    fn wrap(s: &'a str) -> &'a str {
        s
    }
    fn unwrap(o: &'a str) -> &'a str {
        o
    }
}

fn require_all<T>()
where
    for<'x, 'y> T: Assoc<'y>,
    for<'x, 'y> <T as Assoc<'y>>::Out: 'x,
{
}

fn extend_same_universe<T>()
where
    for<'y> T: Assoc<'y>,
    for<'y> <T as Assoc<'y>>::Out: 'y,
{
    require_all::<T>();
    //~^ ERROR `<T as Assoc<'_>>::Out` does not live long enough
}

fn to_static<'a, T>(o: <T as Assoc<'a>>::Out) -> &'static str
where
    for<'x, 'y> T: Assoc<'y>,
    for<'x, 'y> <T as Assoc<'y>>::Out: 'x,
{
    fn inner<T>(o: <T as Assoc<'static>>::Out) -> &'static str
    where
        T: Assoc<'static>,
    {
        <T as Assoc<'static>>::unwrap(o)
    }

    let _ = o;
    inner::<T>(<T as Assoc<'static>>::wrap(""))
}

fn extend_lifetime<'b, T>(s: &'b str) -> &'static str
where
    for<'y> T: Assoc<'y>,
    for<'y> <T as Assoc<'y>>::Out: 'y,
{
    to_static::<T>(<T as Assoc<'b>>::wrap(s))
    //~^ ERROR `<T as Assoc<'_>>::Out` does not live long enough
}

trait Higher<'a> {
    type Out: 'a;
}

trait RequireNested<'x> {}

impl<'x, T> RequireNested<'x> for T
where
    for<'y> T: Higher<'y>,
    for<'y> <T as Higher<'y>>::Out: 'x,
{
}

fn require_nested<T>()
where
    for<'x> T: RequireNested<'x>,
{
}

fn extend_cross_universe<T>()
where
    for<'y> T: Higher<'y>,
    for<'y> <T as Higher<'y>>::Out: 'y,
{
    require_nested::<T>();
    //~^ ERROR `<T as Higher<'_>>::Out` does not live long enough
}

fn main() {
    let local = String::from("hello");
    let _leaked: &'static str = extend_lifetime::<Id>(&local);
}
