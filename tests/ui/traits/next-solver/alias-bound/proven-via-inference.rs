//@ compile-flags: -Znext-solver=globally

// Both alias bounds apply here but result in different constraints for `X`.
// Make sure we don't use the `Proj = u32` bound to infer `X` in that case.
// See trait-system-refactor-initiative#313.

#![crate_type = "lib"]
#![allow(dead_code)]

trait Trait<X> {
    type Proj;
}

trait Outer {
    type Assoc<T, U>: Trait<T> + Trait<U, Proj = u32>;
}

fn project<S: Trait<X>, X>() -> (S::Proj, X) {
    loop {}
}

fn unresolved<T: Outer>() {
    let (_, _) = project::<T::Assoc<u32, i32>, _>();
    //~^ ERROR type annotations needed
}

fn projection_only<T: Outer>() {
    let (p, _) = project::<T::Assoc<u32, i32>, _>();
    //~^ ERROR type annotations needed
    let _: u32 = p;
}

fn later_u32<T: Outer>() {
    // This fails if we use the `Proj = u32` bound to infer `X` as `i32`.
    let (_, x) = project::<T::Assoc<u32, i32>, _>();
    let _: u32 = x;
}
