//@ revisions: full minimal combined lifetime
//@[lifetime] run-pass
//@ aux-build: preference.rs
//@ compile-flags: -Znext-solver=globally

// MaySpec clauses in the environment give us information that allows us to skip
// some borrowck constraints in the current function, because we know that it
// will be checked in the caller function. Full and min specialization don't
// utilize this.

#![feature(lifetime_dependent_specialization, where_clause_attrs)]
#![allow(incomplete_features)]

// Only the defining crate's features vary.
extern crate preference;
use preference::{Keep, Read};

fn read<'a>(x: &'a u8) -> u8
where
    #[rustc_may_spec] &'a u8: Keep,
{
    // Full and minimal specialization prefer the child, requiring 'a: 'static.
    Read::read(x)
    //[full]~^ ERROR borrowed data escapes outside of function
    //[minimal]~^^ ERROR borrowed data escapes outside of function
    //[combined]~^^^ ERROR borrowed data escapes outside of function
}

fn main() { assert_eq!(read(&42), 2); }
