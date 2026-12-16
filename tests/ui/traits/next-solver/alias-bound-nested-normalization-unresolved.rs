//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver

//@[next] check-pass
// Normalize nested alias bounds despite merge ambiguity. See trait-system-refactor-initiative#313.
#![crate_type = "lib"]

trait Inner {
    type This: Outer<Assoc: Trait<IfNormToSelf: Trait<IfNormToSelf = u32>>>;
    //[current]~^ ERROR overflow evaluating the requirement
}

trait Outer {
    type Assoc;
}

trait Trait {
    type IfNormToSelf;
}
