//@ edition: 2024

#![feature(return_type_notation)]

use std::cell::Cell;

trait HasBar {
    async fn bar();
}

struct Example;

impl HasBar for Example {
    async fn bar() {
        let cell = Cell::new(0);
        std::future::ready(()).await;
        cell.set(1);
    }
}

fn foo<T: HasBar>()
where
    T::bar(..): Sync,
{
}

fn main() {
    foo::<Example>();
    //~^ ERROR cannot be shared between threads safely
}

trait RequiresSync {
    async fn run()
    where
        Self::run(..): Sync;
}

fn missing_bound<T: RequiresSync>() {
    drop(T::run());
    //~^ ERROR cannot be shared between threads safely
}
