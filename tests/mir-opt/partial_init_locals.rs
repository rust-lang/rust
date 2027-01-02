//@ compile-flags: -C panic=abort
//@ test-mir-pass: ElaborateDrops
#![feature(partial_init_locals)]
#![crate_type = "lib"]

// Check drop elaboration for partially initialized tuple locals.

struct Droppy;

impl Drop for Droppy {
    fn drop(&mut self) {}
}

// EMIT_MIR partial_init_locals.copy_sibling_and_uninit_drop.ElaborateDrops.diff
pub fn copy_sibling_and_uninit_drop(flag: bool) {
    // CHECK-LABEL: fn copy_sibling_and_uninit_drop(
    // CHECK: let mut _0: ();
    // CHECK: let mut [[tuple:_.*]]: (Droppy, Droppy, u32);
    // CHECK: let mut [[cond:_.*]]: bool;
    // CHECK-NOT: let mut {{_.*}}: bool;
    // CHECK: debug tuple => [[tuple]];
    // CHECK-NOT: const false
    // CHECK-NOT: drop(([[tuple]].1: Droppy))
    // CHECK: drop(([[tuple]].0: Droppy))
    // CHECK-NOT: drop(([[tuple]].1: Droppy))
    let mut tuple: (Droppy, Droppy, u32);
    tuple.0 = Droppy;
    if flag {
        tuple.2 = 1;
    }
}

// EMIT_MIR partial_init_locals.conditional_drop_single_flag.ElaborateDrops.diff
pub fn conditional_drop_single_flag(flag: bool) {
    // CHECK-LABEL: fn conditional_drop_single_flag(
    // CHECK: let mut _0: ();
    // CHECK: let mut [[pair:_.*]]: (Droppy, Droppy);
    // CHECK: let mut {{_.*}}: bool;
    // CHECK: let mut [[drop_flag:_.*]]: bool;
    // CHECK-NOT: let mut {{_.*}}: bool;
    // CHECK: debug pair => [[pair]];
    // CHECK-NOT: drop(([[pair]].1: Droppy))
    // CHECK: [[drop_flag]] = const false;
    // CHECK-NOT: drop(([[pair]].1: Droppy))
    // CHECK: [[drop_flag]] = const true;
    // CHECK-NOT: drop(([[pair]].1: Droppy))
    // CHECK-DAG: drop(([[pair]].0: Droppy))
    // CHECK-DAG: switchInt(copy [[drop_flag]])
    // CHECK-NOT: drop(([[pair]].1: Droppy))
    let mut pair: (Droppy, Droppy);
    if flag {
        pair.0 = Droppy;
    }
}
