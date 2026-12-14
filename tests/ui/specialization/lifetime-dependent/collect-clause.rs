//@ compile-flags: -Znext-solver=globally

// Lower each marked predicate to its own MaySpec clause.

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![feature(return_type_notation, rustc_attrs)]
#![feature(generic_const_parameter_types, adt_const_params, unsized_const_params)]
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

trait WithStaticConst<const N: &'static u8> {}

fn wrong_const_lifetime<'a, const N: &'a u8>()
where
    #[rustc_may_spec] u8: WithStaticConst<N>,
    //~^ ERROR lifetime bound not satisfied
{}

fn static_const_lifetime<'a: 'static, const N: &'a u8>()
where
    #[rustc_may_spec] u8: WithStaticConst<N>,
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
