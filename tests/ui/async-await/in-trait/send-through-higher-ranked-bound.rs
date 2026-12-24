//! Make sure that a future is `Send` when it awaits an `async fn` in a trait
//! through a higher-ranked trait bound.
//!
//! Regression test for <https://github.com/rust-lang/rust/issues/167829>.

//@ known-bug: #167829
//@ edition: 2024

trait TakesRef<Param> {
    async fn take_ref(param: &Param);
}

struct Concrete;

impl<Param> TakesRef<Param> for Concrete {
    async fn take_ref(_param: &Param) {}
}

async fn call_via_higher_ranked_bound<T: for<'a> TakesRef<&'a ()>>() {
    T::take_ref(&&()).await;
}

fn require_send<F: Send>(_future: F) {}

fn main() {
    require_send(call_via_higher_ranked_bound::<Concrete>());
}
