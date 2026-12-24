//@ edition: 2024
//@ known-bug: #167796, #167828
//@ revisions: current next
//@ [current] compile-flags: -Znext-solver=coherence
//@ [next] compile-flags: -Znext-solver=globally
//@ ignore-compare-mode-next-solver (explicit revisions)

// Regression test for #167796. Naively, when we return an opaque type, we want
// to add implied bounds to the opaque type of the implied bounds on the parent.
// However, *just* adding these can result in either cycles when normalizing or
// higher-ranked lifetime errors if/when we lose bounds from the environment (e.g.
// inside a closure).

trait Step {
    async fn step(&self);
}

impl<T> Step for T {
    async fn step(&self) {}
}

async fn run<T: Step>(value: &T) {
    value.step().await;
}

fn check<T: Sync>(value: &T) -> impl Send {
    run(value)
}

async fn recursive<T: Step>(value: &T) {
    value.step().await;
    Box::pin(recursive(value)).await;
}

fn require_send(_: impl Send) {}

fn check_recursive<T: Sync>(value: &T) {
    require_send(recursive(value));
}

fn main() {}
