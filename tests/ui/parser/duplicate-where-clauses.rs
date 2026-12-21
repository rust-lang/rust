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

#[cfg(false)]
type H where where;
//~^ ERROR cannot define duplicate `where` clauses on an item

#[cfg(false)]
type I where where (): Copy;
//~^ ERROR cannot define duplicate `where` clauses on an item

trait Trait {
    type A where (): where (): ;
    //~^ ERROR cannot define duplicate `where` clauses on an item

    // As mentioned above, we once used to incorrectly accept these:

    type B where where;
    //~^ ERROR cannot define duplicate `where` clauses on an item

    type C where where !: Copy;
    //~^ ERROR cannot define duplicate `where` clauses on an item
}

fn main() {}
