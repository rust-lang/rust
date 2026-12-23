//@ edition: 2024
//@ revisions: old next
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ ignore-compare-mode-next-solver (explicit revisions)

fn create_complex_future() -> impl Future<Output = impl ReturnsSend> {
    //[old]~^ ERROR the trait bound `(): ReturnsSend` is not satisfied
    //[next]~^^ ERROR type annotations needed
    async { create_complex_future().await }
    //[old]~^ ERROR recursion in an async block requires
}

trait ReturnsSend {}
fn main() {}
