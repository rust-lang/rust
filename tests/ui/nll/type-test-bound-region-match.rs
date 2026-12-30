//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver

// Regression test for #168378

trait Trait<F> {
    type Assoc;
}

fn require_static<U: 'static>(_: U) {}
fn require_outlives<'b, U: 'b>(_: U) {}

fn static_bound<T>(x: <T as Trait<fn(&())>>::Assoc)
where
    T: Trait<fn(&())>,
    for<'r> T: Trait<fn(&'r ())>,
    for<'r> <T as Trait<fn(&'r ())>>::Assoc: 'static,
{
    require_static(x);
    //~^ ERROR the associated type `<T as Trait<for<'a> fn(&'a ())>>::Assoc` may not live long enough
}

fn param_bound<'b, T>(x: <T as Trait<fn(&())>>::Assoc)
where
    T: Trait<fn(&())>,
    for<'r> T: Trait<fn(&'r ())>,
    for<'r> <T as Trait<fn(&'r ())>>::Assoc: 'b,
{
    require_outlives::<'b, _>(x);
    //~^ ERROR the associated type `<T as Trait<for<'a> fn(&'a ())>>::Assoc` may not live long enough
}

fn ice_case<T>(x: <T as Trait<fn(&())>>::Assoc)
where
    T: Trait<fn(&())>,
    for<'r> T: Trait<fn(&'r ())>,
    for<'r> <T as Trait<fn(&'r ())>>::Assoc: 'r,
{
    require_static(x);
    //~^ ERROR the associated type `<T as Trait<for<'a> fn(&'a ())>>::Assoc` may not live long enough
}

fn nested_binder<T>(x: <T as Trait<fn(for<'a> fn(&'a ()))>>::Assoc)
where
    T: Trait<fn(for<'a> fn(&'a ()))>,
    for<'r> T: Trait<fn(fn(&'r ()))>,
    for<'r> <T as Trait<fn(fn(&'r ()))>>::Assoc: 'static,
{
    require_static(x);
    //~^ ERROR the associated type `<T as Trait<fn(for<'a> fn(&'a ()))>>::Assoc` may not live long enough
}

fn main() {}
