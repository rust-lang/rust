//@ compile-flags: -g -Copt-level=0 -Z verify-llvm-ir
//@ only-64bit

// In #34127, we were getting "invalid subrange count" for ZST arrays longer than i64::MAX.
// It did *seem* to be ok for u64::MAX, but that actually created "DISubrange(count: -1,...)",
// which LLVM treats as an unknown or unspecified count, like we do for slices.
//
// Now we've switched to a DIExpression for these larger lengths.

pub fn main() {
    let _small = [(); 123];
    let _large = [(); isize::MAX as usize];
    let _a = [(); 1 << 63];
    let _b = [(); usize::MAX - 1];
    let _c = [(); usize::MAX];
}

// CHECK-DAG: !DISubrange({{.*}}count: 123{{[,)]}}
// CHECK-DAG: !DISubrange({{.*}}count: 9223372036854775807{{[,)]}}
// CHECK-DAG: !DISubrange({{.*}}count: !DIExpression(DW_OP_constu, 9223372036854775808)
// CHECK-DAG: !DISubrange({{.*}}count: !DIExpression(DW_OP_constu, 18446744073709551614)
// CHECK-DAG: !DISubrange({{.*}}count: !DIExpression(DW_OP_constu, 18446744073709551615)
