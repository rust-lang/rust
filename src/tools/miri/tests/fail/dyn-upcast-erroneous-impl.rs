//! Make sure we don't run into issues like <https://github.com/rust-lang/rust/issues/152410>.

trait Trait {
    fn foo(&self);
}

impl Trait for () {}
//~^ ERROR: not all trait items implemented, missing: `foo`

fn main() {
    let object: *const (dyn Trait + Send) = &();
    let _: *const dyn Send = object as _;
}
