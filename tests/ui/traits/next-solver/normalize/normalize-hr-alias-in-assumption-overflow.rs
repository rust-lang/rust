//@ compile-flags: -Znext-solver

// Adapted from `find-param-recursion-issue-152716.rs`.

trait Trait<'a> {
    type Assoc;
}

fn foo<T>() //~ ERROR: overflow evaluating the requirement `for<'b> <T as Trait<'b>>::Assoc == _`
where
    T: for<'a> Trait<'a, Assoc = for<'b> fn(<T as Trait<'b>>::Assoc)>,
{
}

fn main() {}
