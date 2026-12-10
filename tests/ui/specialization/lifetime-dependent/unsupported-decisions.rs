//@ compile-flags: -Znext-solver=globally
#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![feature(type_alias_impl_trait, trait_alias)]
#![allow(incomplete_features)]

trait Keep {}
trait Derived {}
impl<T: Keep> Derived for T {}

struct Wrap<T>(T);
impl<T: Keep> Keep for Wrap<T> {}
impl Keep for Wrap<OnlyStatic<'static>> {}

fn keep<T>() where #[rustc_may_spec] T: Keep {}
fn marker_is_not_positive_evidence<T>() where #[rustc_may_spec] T: Keep {
    // For T = OnlyStatic<'a>, T: Keep is always false, so the caller's marker holds.
    // Using it as proof of T: Keep would select the blanket impl even for a short 'a.
    keep::<Wrap<T>>();
    //~^ ERROR type annotations needed
}

struct OnlyStatic<'a>(&'a u8);
// Even if Keep is absent, Derived can depend on a lifetime.
impl Derived for OnlyStatic<'static> {}
unsafe impl Send for OnlyStatic<'static> {}
trait SendAlias = Send;
fn send<T>() where #[rustc_may_spec] T: SendAlias {}

fn alias_decisions<'a>() {
    // The alias accepts both a positive and a negative auto-trait decision.
    send::<u8>();
    send::<*const u8>();
    // The explicit impl still requires 'a: 'static through the alias.
    send::<OnlyStatic<'a>>();
    //~^ ERROR lifetime may not live long enough
}

fn hidden() -> impl Sized { OnlyStatic::<'static>(&0) }
fn needs_derived<T>(_: T) where #[rustc_may_spec] T: Derived {}

fn main() {
    // Outside its defining scope the opaque exposes only Sized. The concrete return type's
    // Derived impl cannot justify this call.
    needs_derived(hidden());
    //~^ ERROR type annotations needed
}

mod nested_opaque {
    type Hidden<'a> = impl Sized;
    #[define_opaque(Hidden)]
    fn hide<'a>(x: &'a u8) -> Hidden<'a> { x }

    trait Marker {}
    impl Marker for &'static u8 {}
    struct Wrapper<'a>(&'a u8);
    impl<'a> super::Keep for Wrapper<'a> where Hidden<'a>: Marker {}

    fn conditional<'a>(x: Wrapper<'a>) {
        // The self type is a known struct, but its Keep impl tests an opaque in a where-clause.
        super::needs_derived(x);
        //~^ ERROR type annotations needed
    }
}
