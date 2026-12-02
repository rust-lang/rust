#![feature(generic_const_items)]

trait Tr<P> {
    const K: ()
    where
        P: Copy
    where
        P: Eq; //~ ERROR cannot define duplicate `where` clauses on an item
}

// Test that we error on the first where-clause but also that we don't suggest to swap it with the
// body as it would conflict with the second where-clause.
// FIXME(generic_const_items): We should provide a structured sugg to merge the 1st into the 2nd WC.

impl<P> Tr<P> for () {
    const K: ()
    where //~ ERROR where clauses are not allowed before const item bodies
        P: Eq
    = ()
    where
        P: Copy;
}

// We once used to accidentally accept this:
// FIXME(fmease): Improve diagnostic.
#[cfg(false)]
const _: () where where; //~ ERROR expected one of

fn main() {}
