// Regression test for https://github.com/rust-lang/rust/issues/152410

trait Trait {
    fn foo(&self);
}

impl Trait for () {}
//~^ ERROR not all trait items implemented, missing: `foo`

const OBJECT: *const (dyn Trait + Send) = &();

const _: *const dyn Send = OBJECT as _;

fn main() {}
