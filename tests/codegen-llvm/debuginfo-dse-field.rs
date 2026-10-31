// ignore-tidy-file-linelength
//@ compile-flags: -Copt-level=3 -g -Zverify-llvm-ir -Zmerge-functions=disabled
//@ revisions: CODEGEN OPTIMIZED DISABLE_MIR_DSE
//@[CODEGEN] compile-flags: -Cno-prepopulate-passes
//@[DISABLE_MIR_DSE] compile-flags: -Zmir-enable-passes=-DeadStoreElimination-initial,-DeadStoreElimination-final
//@ only-64bit

#![crate_type = "lib"]
#![feature(core_intrinsics, custom_mir, rustc_attrs)]
#![allow(internal_features, unused)]

use std::intrinsics::mir::*;

#[repr(C)]
pub struct A<'a> {
    pub a: usize,
    pub b: &'a i32,
}

unsafe extern "Rust" {
    #[rustc_nounwind]
    safe fn checkpoint_start();
    #[rustc_nounwind]
    safe fn checkpoint_start_1(_: &i32, _: &(i32, i32));
    #[rustc_nounwind]
    safe fn checkpoint_end();
}

#[unsafe(no_mangle)]
#[custom_mir(dialect = "runtime")]
pub unsafe fn fn0_dead_local() {
    // CHECK-LABEL: define void @fn0_dead_local
    // CHECK: call void @checkpoint_start_1
    // CHECK: #dbg_value(ptr %_1, [[fn0_a:![0-9]+]], !DIExpression(),
    // CHECK: #dbg_value(ptr %_2, [[fn0_a]], !DIExpression(DW_OP_plus_uconst, 4, DW_OP_stack_value),
    // CHECK: #dbg_value(ptr %_1, [[fn0_tuple:![0-9]+]], !DIExpression(DW_OP_LLVM_fragment, 64, 64),
    // CHECK: #dbg_value(ptr %_1, [[fn0_tuple_field_1:![0-9]+]], !DIExpression()
    // CHECK: #dbg_value(ptr %_2, [[fn0_tuple]], !DIExpression(DW_OP_plus_uconst, 4, DW_OP_stack_value, DW_OP_LLVM_fragment, 64, 64)
    // CHECK: #dbg_value(ptr %_2, [[fn0_tuple_field_1]], !DIExpression(DW_OP_plus_uconst, 4, DW_OP_stack_value)
    // CHECK: call void @checkpoint_end
    mir! {
        let c: i32;
        let d: (i32, i32);
        let a: &i32;
        let tuple: (i32, &i32);
        let borrow_c: &i32;
        let borrow_d: &(i32, i32);
        let borrow_tuple: &(i32, &i32);
        debug fn0_a => a;
        debug fn0_tuple => tuple;
        debug fn0_tuple_field_1 => tuple.1;
        {
            c = 1;
            d = (1, 1);
            borrow_c = &c;
            borrow_d = &d;
            Call(RET = checkpoint_start_1(borrow_c, borrow_d), ReturnTo(checkpoint), UnwindUnreachable())
        }
        checkpoint = {
            a = &c;
            a = &d.1;
            // This is `_7 = &(_2.1: i32);` after SROA.
            tuple.1 = &c;
            tuple.1 = &d.1;
            Call(RET = checkpoint_end(), ReturnTo(exit), UnwindUnreachable())
        }
        exit = {
            Return()
        }
    }
}

#[unsafe(no_mangle)]
#[custom_mir(dialect = "runtime")]
pub unsafe fn fn1_dead_field() {
    // CHECK-LABEL: define void @fn1_dead_field
    // CHECK: call void @checkpoint_start_1
    // CHECK-NEXT: #dbg_value(ptr %_2, [[fn1_tuple:![0-9]+]], !DIExpression(DW_OP_LLVM_fragment, 0, 64)
    // CHECK-NEXT: #dbg_value(ptr %_2, [[fn1_tuple_field_0:![0-9]+]], !DIExpression()
    // CHECK-NEXT: #dbg_value(ptr %_3, [[fn1_tuple]], !DIExpression(DW_OP_plus_uconst, 4, DW_OP_stack_value, DW_OP_LLVM_fragment, 0, 64)
    // CHECK-NEXT: #dbg_value(ptr %_3, [[fn1_tuple_field_0]], !DIExpression(DW_OP_plus_uconst, 4, DW_OP_stack_value)
    // CHECK-NEXT: #dbg_value(ptr %_2, [[fn1_tuple]], !DIExpression(DW_OP_LLVM_fragment, 64, 64)
    // CHECK-NEXT: #dbg_value(ptr %_2, [[fn1_tuple_field_1:![0-9]+]], !DIExpression()
    // CHECK-NEXT: #dbg_value(ptr %_3, [[fn1_tuple]], !DIExpression(DW_OP_plus_uconst, 4, DW_OP_stack_value, DW_OP_LLVM_fragment, 64, 64)
    // CHECK-NEXT: #dbg_value(ptr %_3, [[fn1_tuple_field_1]], !DIExpression(DW_OP_plus_uconst, 4, DW_OP_stack_value)
    // CHECK-NEXT: #dbg_value(ptr %_2, [[fn1_tuple_2:![0-9]+]], !DIExpression(DW_OP_LLVM_fragment, 64, 64)
    // CHECK-NEXT: #dbg_value(ptr %_2, [[fn1_tuple_2_field_1:![0-9]+]], !DIExpression(DW_OP_LLVM_fragment, 0, 64)
    // CHECK-NEXT: #dbg_value(ptr %_3, [[fn1_tuple_2]], !DIExpression(DW_OP_plus_uconst, 4, DW_OP_stack_value, DW_OP_LLVM_fragment, 64, 64)
    // CHECK-NEXT: #dbg_value(ptr %_3, [[fn1_tuple_2_field_1]], !DIExpression(DW_OP_plus_uconst, 4, DW_OP_stack_value, DW_OP_LLVM_fragment, 0, 64)
    // CHECK-NEXT: #dbg_value(ptr %_2, [[fn1_tuple_2]], !DIExpression(DW_OP_LLVM_fragment, 128, 64)
    // CHECK-NEXT: #dbg_value(ptr %_2, [[fn1_tuple_2_field_1]], !DIExpression(DW_OP_LLVM_fragment, 64, 64)
    // CHECK-NEXT: #dbg_value(ptr %_3, [[fn1_tuple_2]], !DIExpression(DW_OP_plus_uconst, 4, DW_OP_stack_value, DW_OP_LLVM_fragment, 128, 64)
    // CHECK-NEXT: #dbg_value(ptr %_3, [[fn1_tuple_2_field_1]], !DIExpression(DW_OP_plus_uconst, 4, DW_OP_stack_value, DW_OP_LLVM_fragment, 64, 64)
    // CHECK: call void @checkpoint_end
    mir! {
        let b: i32;
        let c: i32;
        let d: (i32, i32);
        let tuple: (&i32, &i32);
        let tuple_for_2: (&i32, &i32);
        let tuple_2: (i32, (&i32, &i32));
        let borrow_b: &i32;
        let borrow_c: &i32;
        let borrow_d: &(i32, i32);
        let borrow_tuple: &(&i32, &i32);
        let borrow_tuple_2_1: &(&i32, &i32);
        let tuple_2_1: (&i32, &i32);
        debug fn1_tuple => tuple;
        debug fn1_tuple_field_0 => tuple.0;
        debug fn1_tuple_field_1 => tuple.1;
        debug fn1_tuple_2 => tuple_2;
        debug fn1_tuple_2_field_1 => tuple_2.1;
        {
            c = 1;
            b = 1;
            d = (1, 1);
            borrow_c = &c;
            borrow_b = &b;
            borrow_d = &d;
            tuple = (borrow_c, borrow_b);
            borrow_tuple = &tuple;
            tuple_2_1 = (borrow_b, borrow_c);
            tuple_2 = (1, tuple_2_1);
            tuple_2_1 = tuple_2.1;
            borrow_tuple_2_1 = &tuple_2_1;
            Call(RET = checkpoint_start_1(borrow_c, borrow_d), ReturnTo(checkpoint), UnwindUnreachable())
        }
        checkpoint = {
            tuple.0 = &c;
            tuple.0 = &d.1;
            tuple.1 = &c;
            tuple.1 = &d.1;
            tuple_2.1.0 = &c;
            tuple_2.1.0 = &d.1;
            tuple_2.1.1 = &c;
            tuple_2.1.1 = &d.1;
            Call(RET = checkpoint_end(), ReturnTo(exit), UnwindUnreachable())
        }
        exit = {
            Return()
        }
    }
}

// CHECK-DAG: [[fn0_a]] = !DILocalVariable(name: "fn0_a"
// CHECK-DAG: [[fn0_tuple]] = !DILocalVariable(name: "fn0_tuple"
// CHECK-DAG: [[fn0_tuple_field_1]] = !DILocalVariable(name: "fn0_tuple_field_1"
// CHECK-DAG: [[fn1_tuple]] = !DILocalVariable(name: "fn1_tuple"
// CHECK-DAG: [[fn1_tuple_field_0]] = !DILocalVariable(name: "fn1_tuple_field_0"
// CHECK-DAG: [[fn1_tuple_field_1]] = !DILocalVariable(name: "fn1_tuple_field_1"
// CHECK-DAG: [[fn1_tuple_2]] = !DILocalVariable(name: "fn1_tuple_2"
// CHECK-DAG: [[fn1_tuple_2_field_1]] = !DILocalVariable(name: "fn1_tuple_2_field_1"
