struct A where (): Sized where (): Sized {}
//~^ ERROR cannot define duplicate `where` clauses on an item

fn b() where (): Sized where (): Sized {}
//~^ ERROR cannot define duplicate `where` clauses on an item

enum C where (): Sized where (): Sized {}
//~^ ERROR cannot define duplicate `where` clauses on an item

struct D where (): Sized, where (): Sized {}
//~^ ERROR cannot define duplicate `where` clauses on an item

fn e() where (): Sized, where (): Sized {}
//~^ ERROR cannot define duplicate `where` clauses on an item

enum F where (): Sized, where (): Sized {}
//~^ ERROR cannot define duplicate `where` clauses on an item

#[cfg(false)]
type G where [(); 1]: Copy where String: Clone;
//~^ ERROR cannot define duplicate `where` clauses on an item

// We once used to incorrectly accept consecutive where-clauses on type aliases (and thus associated
// types) if the leading where-clause was empty. Rephrased, we used to accept bodiless type aliases
// with two where-clauses where the first one was empty:

// FIXME(fmease): Improve diagnostic.
fn barrier0() { type H where where; }
//~^ ERROR expected one of

// FIXME(fmease): Improve diagnostic.
fn barrier1() { type I where where (): Copy; }
//~^ ERROR expected one of

trait Trait0 {
    type A where (): where (): ;
    //~^ ERROR cannot define duplicate `where` clauses on an item
}

// As mentioned above, we once used to incorrectly accept these:

trait Trait1 {
    // FIXME(fmease): Improve diagnostic.
    type B where where;
    //~^ ERROR expected one of
}

trait Trait2 {
    // FIXME(fmease): Improve diagnostic.
    type C where where !: Copy;
    //~^ ERROR expected one of
}

fn main() {}
