//@ revisions: const_op const_trait_impl both none
//@ act-as-stable
//@ normalize-stderr: "dev release channel" -> "stable release channel"
//@ normalize-stderr: "nightly release channel" -> "stable release channel"
// Issue #106089.
#![cfg_attr(any(const_op, both), feature(const_ops))]
//[const_op,both]~^ ERROR: `#![feature]` may not be used
#![cfg_attr(any(const_trait_impl, both), feature(const_trait_impl))]
//[const_trait_impl]~^ ERROR: `#![feature]` may not be used

mod a {
    // const method & const impl
    use std::ops::Neg;
    pub struct Foo(i32);

    const impl Neg for Foo {
    //[none,const_op]~^ ERROR: const trait impls are experimental
    //[none,const_trait_impl]~^^ ERROR: use of unstable const library feature `const_ops`
        type Output = Foo;
        fn neg(self) -> Foo {
            Foo(-self.0)
        }
    }

    pub const A: Foo = Neg::neg(Foo(1));
    //[const_op,none]~^ ERROR: cannot call conditionally-const method `<a::Foo as std::ops::Neg>::neg` in constants
    //[none,const_trait_impl]~^^ ERROR: `std::ops::Neg` is not yet stable as a const trait
    pub const B: Foo = -Foo(1);
    //[const_op,none]~^ ERROR: cannot call conditionally-const operator in constants
    //[none,const_trait_impl]~^^ ERROR: `std::ops::Neg` is not yet stable as a const trait
}

mod b {
    use std::ops::Neg;
    pub struct Foo(i32);

    impl Neg for Foo {
        type Output = Foo;
        fn neg(self) -> Foo {
            Foo(-self.0)
        }
    }

    pub const A: Foo = Neg::neg(Foo(1));
    //[none,const_op]~^ ERROR: cannot call non-const method `<b::Foo as std::ops::Neg>::neg` in constants
    //[const_trait_impl,both]~^^ ERROR: the trait bound `b::Foo: const std::ops::Neg` is not satisfied
    pub const B: Foo = -Foo(1);
    //[none,const_op]~^ ERROR: cannot call non-const operator in constants
    //[const_trait_impl,both]~^^ ERROR: the trait bound `b::Foo: const std::ops::Neg` is not satisfied
}

mod c {
    trait Neg {
        type Output;
        fn neg(self) -> Self::Output;
    }

    pub struct Foo(i32);

    impl Neg for Foo {
        type Output = Foo;
        fn neg(self) -> Foo {
            Foo(-self.0)
        }
    }

    pub const A: Foo = Neg::neg(Foo(1));
    //[none,const_op,const_trait_impl,both]~^ ERROR: cannot call non-const method `<c::Foo as c::Neg>::neg` in constants
}

mod d {
    const trait Neg {
    //[none,const_op]~^ ERROR: const trait impls are experimental
        type Output;
        fn neg(self) -> Self::Output;
    }

    pub struct Foo(i32);

    impl Neg for Foo {
        type Output = Foo;
        fn neg(self) -> Foo {
            Foo(-self.0)
        }
    }

    pub const A: Foo = Neg::neg(Foo(1));
    //[none,const_op]~^ ERROR: cannot call non-const method `<d::Foo as d::Neg>::neg` in constants
    //[const_trait_impl,both]~^^ ERROR: the trait bound `d::Foo: const d::Neg` is not satisfied
}

mod e {
    trait Neg {
        type Output;
        fn neg(self) -> Self::Output;
    }

    pub struct Foo(i32);

    const impl Neg for Foo {
    //[none,const_op]~^ ERROR: const trait impls are experimental
    //[both,none,const_op,const_trait_impl]~^^ ERROR: const `impl` for trait `Neg` which is not `const`
        type Output = Foo;
        fn neg(self) -> Foo {
            Foo(-self.0)
        }
    }

    pub const A: Foo = Neg::neg(Foo(1));
    //[none,const_op,const_trait_impl,both]~^ ERROR: cannot call non-const method `<e::Foo as e::Neg>::neg` in constants
}

mod f {
    const trait Neg {
    //[none,const_op]~^ ERROR: const trait impls are experimental
        type Output;
        fn neg(self) -> Self::Output;
    }

    pub struct Foo(i32);

    const impl Neg for Foo {
    //[none,const_op]~^ ERROR: const trait impls are experimental
        type Output = Foo;
        fn neg(self) -> Foo {
            Foo(-self.0)
        }
    }

    pub const A: Foo = Neg::neg(Foo(1));
    //[none,const_op]~^ ERROR: cannot call conditionally-const method `<f::Foo as f::Neg>::neg` in constants
}

fn main() {}
