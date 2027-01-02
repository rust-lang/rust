//@ edition: 2021
//@ compile-flags: -Znext-solver

// The next solver should explain which impl is not general enough, see
// <https://github.com/rust-lang/trait-system-refactor-initiative/issues/290>.

#![feature(auto_traits)]

trait Trait {
    type Assoc<'a>
    where
        Self: 'a;
}

impl<T> Trait for T {
    type Assoc<'a> = ()
    where
        Self: 'a;
}

auto trait Foo {}
impl<T> Foo for &T {}

async fn inner<'a, T: Trait + 'a>(_: T, x: T::Assoc<'a>) -> T::Assoc<'a> {
    std::future::ready(x).await
}

async fn outer<'a>() {
    let x = 1u32;
    inner(&x, ()).await;
}

// The first reference is fine, so we should not mention it.
async fn two_refs<'a>() {
    let s: &'static u8 = &1;
    std::future::ready(()).await;
    let x = 1u32;
    inner(&x, ()).await;
    drop(s);
}

// The error comes from a nested goal of the `Send` impl.
trait Static {}
impl Static for &'static u32 {}

struct Wrapper<T>(T);
unsafe impl<T: Static> Send for Wrapper<T> {}

async fn nested_impl() {
    let x = 1u32;
    let wrapper = Wrapper(&x);
    std::future::ready(()).await;
    drop(wrapper);
}

fn is_send<T: Send>(_: T) {}
fn is_foo<T: Foo>(_: T) {}

fn main() {
    is_send(outer());
    //~^ ERROR implementation of `Send` is not general enough
    is_foo(outer());
    //~^ ERROR implementation of `Foo` is not general enough
    is_send(two_refs());
    //~^ ERROR implementation of `Send` is not general enough
    is_send(nested_impl());
    //~^ ERROR implementation of `Static` is not general enough
}
