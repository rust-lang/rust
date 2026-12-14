//@ compile-flags: -Znext-solver=globally

// We require that specialized impls have the same impl header as the parent base
// impl, and only add one rewriteable bound.

#![feature(lifetime_dependent_specialization)]
#![feature(const_trait_impl, negative_impls, associated_type_defaults)]
#![allow(incomplete_features)]

trait Keep {}
trait Other {}
impl Keep for &'static u8 {}
impl Other for &'static u8 {}

// Specialized impls cannot use a different self type.
trait Narrow: Sized { fn read(self); }
impl<T> Narrow for T { default fn read(self) {} }
impl<U: Keep> Narrow for Vec<U> { fn read(self) {} }
//~^ ERROR lifetime-dependent specialization requires the same impl header

// We can't use a non one-to-one mapping of param substitution.
trait Repeated<A>: Sized { fn read(self); }
impl<T, A> Repeated<A> for T { default fn read(self) {} }
impl<U: Keep> Repeated<U> for U { fn read(self) {} }
//~^ ERROR lifetime-dependent specialization requires the same impl header

// Specialized impls can't use a specific instantation of trait args.
trait NarrowArgument<A>: Sized { fn read(self); }
impl<T, A> NarrowArgument<A> for T { default fn read(self) {} }
impl<U: Keep, const N: usize> NarrowArgument<[(); N]> for U { fn read(self) {} }
//~^ ERROR lifetime-dependent specialization requires the same impl header

// The same one-to-one rule applies to two independent lifetime parameters.
trait Tied<'a, 'b>: Sized { fn read(self); }
impl<'a, 'b, T> Tied<'a, 'b> for T { default fn read(self) {} }
impl<'a, U: Keep> Tied<'a, 'a> for U { fn read(self) {} }
//~^ ERROR lifetime-dependent specialization requires the same impl header

// We only allow one extra bound.
trait Extra: Sized { fn read(self); }
impl<T> Extra for T { default fn read(self) {} }
impl<T: Keep + Other> Extra for T { fn read(self) {} }
//~^ ERROR lifetime-dependent specialization requires one positive trait bound

// This is actually *two* bounds.
trait Projection: Sized { fn read(self); }
impl<T> Projection for T { default fn read(self) {} }
impl<T: Iterator<Item = u8>> Projection for T { fn read(self) {} }
//~^ ERROR lifetime-dependent specialization requires one positive trait bound

// Copy implies Clone, so coherence orders these impls. The child still replaced a parent clause.
trait Replace: Sized { fn read(self); }
impl<T: Clone> Replace for T { default fn read(self) {} }
impl<T: Copy> Replace for T { fn read(self) {} }
//~^ ERROR lifetime-dependent specialization must retain the bounds of the parent impl

// We currently require the trait to be `Sized`.
trait NotSized { fn read(self); }
impl<T> NotSized for T { default fn read(self) {} }
impl<T: Keep> NotSized for T { fn read(self) {} }
//~^ ERROR lifetime-dependent specialization requires positive, non-const impls of an ordinary `Sized` trait

// The specialized impl cannot add a const requirement.
const trait ConstRead: Sized { fn read(&self); }
impl<T> ConstRead for T { default fn read(&self) {} }
const impl<T: Copy> ConstRead for T { fn read(&self) {} }
//~^ ERROR lifetime-dependent specialization requires positive, non-const impls

// Negative impls cannot be specialized.
trait Negative: Sized {}
impl<T> !Negative for T {}
impl<T: Copy> !Negative for T {}
//~^ ERROR lifetime-dependent specialization requires positive, non-const impls

// Even if a param *only* appears in new bounds, we cannot add it.
trait KeepAt<'a> {}
trait Spec: Sized {}
impl<T> Spec for T {}
impl<'a, T: KeepAt<'a>> Spec for T {}
//~^ ERROR lifetime-dependent specialization requires the same impl header

// The extra bound must only contain args present in the impl header.
trait OtherAt<'a> {}
trait Correlated: Sized {}
impl<'a, T: KeepAt<'a>> Correlated for T {}
impl<'b, T: KeepAt<'b> + OtherAt<'b>> Correlated for T {}
//~^ ERROR the added specialization bound must use only parameters determined by the impl header

// The extra bound must only contain *constrained* args present in the impl header.
trait Erase { type Out; }
impl<T> Erase for T { type Out = (); }
trait ViaProjection<A>: Sized {}
impl<'a, T> ViaProjection<<&'a () as Erase>::Out> for T {}
impl<'b, T: KeepAt<'b>> ViaProjection<<&'b () as Erase>::Out> for T {}
//~^ ERROR the added specialization bound must use only parameters determined by the impl header

fn main() {}
