//@ revisions: WASM x86_64
//@ [WASM] only-wasm32
//@ [WASM] check-pass
//@ [x86_64] only-x86_64

#![allow(dead_code, unexpected_cfgs)]

trait A {
    fn foo(&self);

    #[cfg_attr(wasm, target_feature(enable = "bulk-memory"))]
    //[WASM]~^ WARN `#[target_feature(..)]` cannot be applied to safe trait method
    //[WASM]~| WARN this was previously accepted by the compiler but is being phased out
    #[cfg_attr(not(wasm), target_feature(enable = "adx"))]
    //[x86_64]~^ ERROR `#[target_feature(..)]` cannot be applied to safe trait method
    fn bar() {}
}

struct B;

impl A for B {
    #[cfg_attr(wasm, target_feature(enable = "bulk-memory"))]
    //[WASM]~^ WARN `#[target_feature(..)]` cannot be applied to safe trait method
    //[WASM]~| WARN this was previously accepted by the compiler but is being phased out
    #[cfg_attr(not(wasm), target_feature(enable = "adx"))]
    //[x86_64]~^ ERROR `#[target_feature(..)]` cannot be applied to safe trait method
    fn foo(&self) {}
    //[x86_64]~^ ERROR method `foo` has an incompatible type for trait [E0053]
}

fn main() {}
