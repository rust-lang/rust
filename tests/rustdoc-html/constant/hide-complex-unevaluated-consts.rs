// Regression test for issue #97933.
//
// Test that certain unevaluated constant expressions that are
// deemed too verbose or complex and that may leak private or
// `doc(hidden)` struct fields are not displayed in the documentation.
//
// Read the documentation of `rustdoc::clean::utils::print_const_expr`
// for further details.

//@ has hide_complex_unevaluated_consts/trait.Container.html
pub trait Container {
    // A helper constant that prevents const expressions containing it
    // from getting fully evaluated since it doesn't have a body and
    // thus is non-reducible. This allows us to specifically test the
    // pretty-printing of *unevaluated* consts.
    const ABSTRACT: i32;

    // Ensure that the private field does not get leaked:
    //
    //@ has - '//*[@id="associatedconstant.STRUCT0"]' \
    //        'const STRUCT0: Struct = _'
    const STRUCT0: Struct = Struct { private: () };

    //@ has - '//*[@id="associatedconstant.STRUCT1"]' \
    //        'const STRUCT1: (Struct,) = _'
    const STRUCT1: (Struct,) = (Struct{private: /**/()},);

    //@ has - '//*[@id="associatedconstant.STRUCT2"]' \
    //        'const STRUCT2: Record = Record { public: 5 }'
    const STRUCT2: Record = Record { public: 5 };

    // Test that we do not show the incredibly verbose match expr:
    //
    //@ has - '//*[@id="associatedconstant.MATCH0"]' \
    //        'const MATCH0: i32 = match 234 { 0 => 1, _ => Self::ABSTRACT, }'
    const MATCH0: i32 = match 234 {
        0 => 1,
        _ => Self::ABSTRACT,
    };

    //@ has - '//*[@id="associatedconstant.MATCH1"]' \
    //        'const MATCH1: bool = match Self::ABSTRACT { _ => true, }'
    const MATCH1: bool = match Self::ABSTRACT {
        _ => true,
    };

    // Check that we show complex (arithmetic) operations.
    //@ has - '//*[@id="associatedconstant.ARITH_OPS"]' \
    //        'const ARITH_OPS: i32 = Self::ABSTRACT * 2 + 1'
    const ARITH_OPS: i32 = Self::ABSTRACT * 2 + 1;
}

pub struct Struct { private: () }

pub struct Record { pub public: i32 }
