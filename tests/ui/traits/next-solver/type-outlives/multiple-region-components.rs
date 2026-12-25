//@ compile-flags: -Znext-solver=globally

// We emit one error per region component, as we no longer know which type they came from.

#![crate_type = "lib"]

trait StaticTy {
    type Item<'a, 'b>: 'static;
}

impl StaticTy for () {
    type Item<'a, 'b> = (&'a u8, Vec<&'b u8>);
    //~^ ERROR lifetime bound not satisfied
    //~| ERROR lifetime bound not satisfied
}

trait Gat {
    type Assoc<'x>
    where
        Self: 'x;
}

impl<'p, 'q> Gat for (&'p (), &'q ()) {
    type Assoc<'x> = ();
    //~^ ERROR lifetime bound not satisfied
    //~| ERROR lifetime bound not satisfied
}
