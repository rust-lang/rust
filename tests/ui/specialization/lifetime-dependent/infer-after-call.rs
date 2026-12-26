//@ revisions: pass fail
//@[pass] check-pass
//@ compile-flags: -Znext-solver=globally

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

trait Keep<T> {}
struct Slot<const N: usize>;
impl Keep<Slot<0>> for () {}

fn bounded<T>(_: &Option<T>) where #[rustc_may_spec] (): Keep<T> {}

trait At<'a, T> {}
impl<T> At<'static, T> for () {}
fn at<'a, T>(_: T) where #[rustc_may_spec] (): At<'a, T> {}

fn forward_after_inference<'a>() where #[rustc_may_spec] (): At<'a, u8> {
    let x = 0;
    // The impl needs 'a: 'static. The may_spec bound can only matched once x is inferred to be u8.
    at::<'a, _>(x);
    let _: u8 = x;
}

// We can't use the may_spec bound to infer `T`.
#[cfg(fail)]
fn cannot_infer_from_marker() where #[rustc_may_spec] (): Keep<u8> {
    bounded(&None);
    //[fail]~^ ERROR type annotations needed
}

fn main() {
    // Both calls become decidable once the later annotation rules out the impl.
    let x = None;
    bounded(&x);
    let _: Option<u8> = x;

    let x = Some(Slot);
    bounded(&x);
    let _: Option<Slot<1>> = x;
}
