#![feature(rustdoc_internals)]

trait Mine {}

// This one is fine
#[doc(fake_variadic)]
impl<T> Mine for (T,) {}

trait Mine2 {}

// This one is not
#[doc(fake_variadic)] //~ ERROR
impl<T, U> Mine for (T,U) {}

// These aren't either
#[doc(fake_variadic)] //~ ERROR
impl<T, U> Mine2 for fn(T, U) {}

struct Wrapper<T>(T);

#[doc(fake_variadic)] //~ ERROR
impl<T, U> Mine2 for Wrapper<(T, U)> {}

// This one is not an impl
#[doc(fake_variadic)] //~ ERROR
struct NotAnImpl;

fn main() {}
