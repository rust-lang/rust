//@ revisions: legacy constraints min_coroutines full
//@ edition: 2024
//@[legacy] compile-flags: -Znext-solver=globally
//@[constraints] compile-flags: -Znext-solver=globally -Zassumptions-on-binders=constraints
//@[min_coroutines] compile-flags: -Znext-solver=globally -Zassumptions-on-binders=min_coroutines
//@[full] compile-flags: -Znext-solver=globally -Zassumptions-on-binders
//@[min_coroutines] check-pass
//@[full] check-pass

// Check that we don't eagerly handle placeholders under `constraints`.

struct Message<'a: 'static>(&'a str);

// Suppress the auto trait candidate and require the region to be `'static`.
unsafe impl Send for Message<'static> {}

fn require_send<T: Send>(_: T) {}

fn main() {
    require_send(async {
        //[legacy]~^ ERROR: higher-ranked lifetime error
        //[constraints]~^^ ERROR: higher-ranked lifetime error
        let msg = Message("hello");
        async {}.await;
        println!("{}", msg.0);
    });
}
