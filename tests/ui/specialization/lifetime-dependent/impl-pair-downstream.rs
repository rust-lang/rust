//@ revisions: lifetime minimal full dispatch missing
//@[dispatch] run-pass
//@ aux-build: lifetime_parent.rs
//@ compile-flags: -Znext-solver=globally

// Because the base impl must include MaySpec clauses covering the specialized
// impl, we require that the specialized impl is in the same crate as the parent
// impl.

#![cfg_attr(lifetime, feature(lifetime_dependent_specialization))]
#![cfg_attr(minimal, feature(min_specialization))]
#![cfg_attr(full, feature(specialization))]
#![allow(incomplete_features)]

extern crate lifetime_parent;
use lifetime_parent::Value;

struct Local;
// Disjoint from both upstream impls.
impl Value for Local { fn value() -> u8 { 3 } }

#[cfg(full)]
impl IntoIterator for &Local {
    type Item = ();
    type IntoIter = std::iter::Empty<()>;
    fn into_iter(self) -> Self::IntoIter { std::iter::empty() }
}

#[cfg(any(lifetime, minimal, full))]
impl Value for Box<Local> {
//[lifetime]~^ ERROR cannot specialize an upstream lifetime-dependent impl
//[minimal]~^^ ERROR cannot specialize an upstream lifetime-dependent impl
//[full]~^^^ ERROR cannot specialize an upstream lifetime-dependent impl
    #[cfg(not(full))]
    fn value() -> u8 { 4 }
}

#[cfg(missing)]
fn missing<T>() -> u8 {
    <Box<T> as Value>::value()
    //[missing]~^ ERROR type annotations needed
}

fn main() {
    assert_eq!(Local::value(), 3);
    assert_eq!(Box::<u8>::value(), 1);
    assert_eq!(Box::<Vec<u8>>::value(), 2);
}
