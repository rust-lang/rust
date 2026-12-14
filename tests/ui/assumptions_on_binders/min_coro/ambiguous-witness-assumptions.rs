//@ known-bug: unknown
// FIXME(-Zassumptions-on-binders): Unsure why this doesn't pass.
//@ edition: 2021
//@ compile-flags: -Zassumptions-on-binders=min_coroutines -Znext-solver=globally

use std::future::Future;

struct MyStruct<'a, T: 'a>(&'a T);
unsafe impl<'a, T: 'a> Send for MyStruct<'a, T> {}

fn make_generic_fut<T>() -> impl Future<Output = T> {
    async {
        let x: Option<MyStruct<'_, T>> = None;
        async {}.await;
        drop(x);
        todo!()
    }
}

fn require_send<F: Send>(_: &F) {}

// Proving `Opaque<?x>: Send` enters the coroutine witness binder before `?x` is known, so
// computing witness assumptions fails and must yield ambiguity until `?x` is constrained.
fn test_opaque_infer_var<'a>() {
    let fut = make_generic_fut();
    require_send(&fut);
    let _: &dyn Future<Output = &'a u8> = &fut;
}

fn main() {}
