//@ compile-flags: -O -Zmir-opt-level=2

#![crate_type = "lib"]

pub struct Foo<T>(T);

// EMIT_MIR match_branch_simplification_user_ty.with_user_ty.MatchBranchSimplification.diff
//
// CHECK-LABEL: fn with_user_ty
// CHECK-NOT: switchInt
pub fn with_user_ty(x: &'static u8) -> Foo<&'static u8> {
    if *x == 0 { Foo::<&'static u8>(x) } else { Foo::<&'static u8>(x) }
}

// EMIT_MIR match_branch_simplification_user_ty.without_user_ty.MatchBranchSimplification.diff
//
// CHECK-LABEL: fn without_user_ty
// CHECK-NOT: switchInt
pub fn without_user_ty(x: &'static u8) -> Foo<&'static u8> {
    if *x == 0 { Foo(x) } else { Foo(x) }
}
