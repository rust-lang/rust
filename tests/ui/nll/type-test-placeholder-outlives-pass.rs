//@ check-pass
//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver

// Regression test for #168331

trait Assoc<'a> {
    type Out: 'a;
}

fn require_same<T>()
where
    for<'x> T: Assoc<'x>,
    for<'x> <T as Assoc<'x>>::Out: 'x,
{
}

fn require_all<T>()
where
    for<'x, 'y> T: Assoc<'y>,
    for<'x, 'y> <T as Assoc<'y>>::Out: 'x,
{
}

fn same_placeholder<T>()
where
    for<'y> T: Assoc<'y>,
    for<'y> <T as Assoc<'y>>::Out: 'y,
{
    require_same::<T>();
}

fn static_outlives_placeholders<T>()
where
    for<'y> T: Assoc<'y>,
    for<'y> <T as Assoc<'y>>::Out: 'static,
{
    require_all::<T>();
}

fn universal_static_outlives_placeholders<'a, T>()
where
    'a: 'static,
    for<'y> T: Assoc<'y>,
    for<'y> <T as Assoc<'y>>::Out: 'a,
{
    require_all::<T>();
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

fn static_outlives_nested_placeholders<T>()
where
    for<'y> T: Higher<'y>,
    for<'y> <T as Higher<'y>>::Out: 'static,
{
    require_nested::<T>();
}

fn universal_static_outlives_nested_placeholders<'a, T>()
where
    'a: 'static,
    for<'y> T: Higher<'y>,
    for<'y> <T as Higher<'y>>::Out: 'a,
{
    require_nested::<T>();
}

fn main() {}
