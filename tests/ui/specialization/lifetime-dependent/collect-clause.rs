//@ compile-flags: -Znext-solver=globally
#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![feature(return_type_notation, rustc_attrs)]
#![allow(incomplete_features, internal_features)]

trait Super {
    fn inherited(&self);
}

trait Keep<'a, U>: Super {
    fn keep(&self);
}

#[rustc_dump_clauses]
fn example<'a, T, U: Clone>(x: T, y: U)
    //~^ ERROR rustc_dump_clauses
where
    #[rustc_may_spec] T: Keep<'a, U>,
{
    y.clone();
    x.keep();
    //~^ ERROR no method named `keep`
    x.inherited();
    //~^ ERROR no method named `inherited`
}

trait WithConst<const B: bool> {}

fn wrong_const<T, const N: usize>()
where
    #[rustc_may_spec] T: WithConst<N>,
    //~^ ERROR the constant `N` is not of type `bool`
{}

trait Borrow {
    fn get(&self) -> impl Copy + '_;
}

fn implicit_binder<T: Borrow>()
where
    #[rustc_may_spec] T::get(..): Copy,
    //~^ ERROR binders are not allowed in lifetime-dependent specialization bounds
{}

fn main() {}
