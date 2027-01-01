struct AssertCopy<T: Copy>(T);

trait Foo {
    type Assoc;
    type Other;
    const X: Self::Other;
    fn my_method() -> Self::Assoc;
}

impl Foo for bool {
    type Assoc = AssertCopy<String>; //~ ERROR: E0277
    type Other = Self::Assoc; // ok
    const X: Self::Other = panic!(); // ok
    fn my_method() -> Self::Assoc { // ok
        panic!();
    }
}

trait Trait {
    type Assoc<T: Trait>;
}
struct Overflow;
impl Trait for Overflow {
    // Ensure the following error *is* emitted.
    type Assoc<T: Trait> = T::Assoc<usize>; //~ ERROR: E0277
}

fn main() {}
