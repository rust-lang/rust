//@ compile-flags: -Znext-solver=globally

// Inference of X must remain ambiguous when both alias bounds are applicable.
// Regression test for #166614.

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

fn explicit_u32<T: Outer>() {
    let (_, x) = project::<T::Assoc<u32, i32>, u32>();
    let _: u32 = x;
}

fn explicit_i32<T: Outer>() {
    let (p, x) = project::<T::Assoc<u32, i32>, i32>();
    let _: i32 = x;
    let _: u32 = p;
}

fn later_u32<T: Outer>() {
    let (_, x) = project::<T::Assoc<u32, i32>, _>();
    let _: u32 = x;
}

fn later_i32<T: Outer>() {
    let (p, x) = project::<T::Assoc<u32, i32>, _>();
    let _: i32 = x;
    let _: u32 = p;
}

fn invalid_projection<T: Outer>() {
    let (p, _) = project::<T::Assoc<u32, i32>, i32>();
    let _: i32 = p;
    //~^ ERROR mismatched types
}

fn invalid_trait_argument<T: Outer>() {
    let _ = project::<T::Assoc<u32, i32>, bool>();
    //~^ ERROR the trait bound
    //~| ERROR the trait bound
}
