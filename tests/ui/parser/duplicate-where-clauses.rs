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

// We once used to incorrectly accept this:
// FIXME(fmease): Improve diagnostic.
fn barrier() { type H where where; }
//~^ ERROR expected one of

trait I {
    type A where (): where (): ;
    //~^ ERROR cannot define duplicate `where` clauses on an item

    // We once used to incorrectly accept this:
    // FIXME(fmease): Improve diagnostic.
    type B where where;
    //~^ ERROR expected one of
}

fn main() {}
