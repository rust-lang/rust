//@ compile-flags: -Znext-solver
//@ check-pass

// Regression test for trait-system-refactor-initiative#313.
//
// `Self::This::Assoc: Trait` has two alias-bound candidates here. One of them
// trivially holds, the other one results in a cycle and is ambiguous. We still
// want to treat `Self::This::Assoc::IfNormToSelf` as rigid in this case.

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
