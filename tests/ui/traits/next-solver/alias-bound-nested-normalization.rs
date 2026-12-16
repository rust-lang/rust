//@ compile-flags: -Znext-solver
//@ check-pass

// An ambiguous merge of alias bounds should not prevent normalization
// from using the alias bounds. See trait-system-refactor-initiative#313.

trait Inner {
    type This: Outer<Assoc: Trait<IfNormToSelf: Trait>>;
}

trait Outer {
    type Assoc;
}

trait Trait {
    type IfNormToSelf;
}

fn main() {}
