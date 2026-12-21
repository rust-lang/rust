// Ensure that we permit leading where clauses on associated types in traits
// (for backward compatibility) and lint on them.

//@ check-pass
//@ run-rustfix

#![feature(associated_type_defaults)]
#![allow(dead_code)]

trait Trait {
    type Assoc1 where u32: Copy = ();
    //~^ WARNING where clause not allowed here

    type Assoc2 where u32: Copy = () where i32: Copy;
    //~^ WARNING where clause not allowed here
}

fn main() {}
