//@ check-pass
//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver

// Regression test for #168378

trait Trait<F> {
    type Assoc;
}

fn require_static<U: 'static>(_: U) {}
fn require_outlives<'b, U: 'b>(_: U) {}

fn free_region_static<'a, T>(x: <T as Trait<fn(&'a ())>>::Assoc)
where
    for<'r> T: Trait<fn(&'r ())>,
    for<'r> <T as Trait<fn(&'r ())>>::Assoc: 'static,
{
    require_static(x);
}

fn free_region_outlives<'a, T>(x: <T as Trait<fn(&'a ())>>::Assoc)
where
    for<'r> T: Trait<fn(&'r ())>,
    for<'r> <T as Trait<fn(&'r ())>>::Assoc: 'r,
{
    require_outlives::<'a, _>(x);
}

type Pair<'x> = fn(&(), &'x ());

fn inner_and_outer_regions<'a, T>(x: <T as Trait<Pair<'a>>>::Assoc)
where
    for<'r> T: Trait<Pair<'r>>,
    for<'r> <T as Trait<Pair<'r>>>::Assoc: 'r,
{
    require_outlives::<'a, _>(x);
}

trait GatTrait {
    type Assoc<'a, 'b>
    where
        Self: 'b;

    fn get<'b>(&'b mut self) -> for<'a> fn(Self::Assoc<'a, 'b>);
}

fn escaping_bound_var_in_test_ty<T: GatTrait>(mut t: T)
where
    for<'a, 'b> T::Assoc<'a, 'b>: 'static,
{
    let f = t.get();
    let _g = t.get();
    let _copy = f;
}

trait NestedGatTrait {
    type Assoc<'b, F, G>;
}

fn get_nested<'b, T: NestedGatTrait>(_: &'b mut T) -> for<'a> fn(T::Assoc<'b, fn(&'a ()), &'a ()>) {
    loop {}
}

fn escaping_bound_var_under_binder<T: NestedGatTrait>(mut t: T)
where
    for<'a, 'b> T::Assoc<'b, fn(&'a ()), &'a ()>: 'static,
{
    let f = get_nested(&mut t);
    let _g = get_nested(&mut t);
    let _copy = f;
}

fn main() {}
