//@ compile-flags: -C opt-level=3
//@ only-x86_64
//@ needs-deterministic-layouts

#![crate_type = "lib"]

#[no_mangle]
// CHECK-LABEL: @iter_cycle_range_next
pub fn iter_cycle_range_next(
    it: &mut std::iter::Cycle<std::range::legacy::Range<u32>>,
) -> Option<u32> {
    // CHECK-SAME: (ptr{{.*}} %[[CYCLE:.+]])
    // CHECK-NEXT: start:
    // CHECK: %[[ITER_STARTP:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 8
    // CHECK: %[[ITER_ENDP:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 12
    // CHECK: %[[START:.+]] = load i32, ptr %[[ITER_STARTP]], align 4
    // CHECK: %[[END:.+]] = load i32, ptr %[[ITER_ENDP]], align 4
    // CHECK: %[[CMP:.+]] = icmp ult i32 %[[START]], %[[END]]
    //  if `iter` is empty, we clone `orig` over it, otherwise we icnrement `iter.start`
    // CHECK: br i1 %[[CMP]], label %[[RANGE_NEXT:.+]], label %[[CLONE:.+]]

    // CHECK: [[CLONE]]:
    // CHECK: %[[ORIG_START:.+]] = load i32, ptr %[[CYCLE]], align 4
    // CHECK: %[[ORIG_ENDP:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 4
    // CHECK: %[[ORIG_END:.+]] = load i32, ptr %[[ORIG_ENDP]], align 4
    // CHECK: store i32 %[[ORIG_START]], ptr %[[ITER_STARTP]], align 4
    // CHECK: store i32 %[[ORIG_END]], ptr %[[ITER_ENDP]], align 4
    // CHECK: %[[EMPTY_CHK:.+]] = icmp ult i32 %[[ORIG_START]], %[[ORIG_END]]
    //  if the `orig` is empty, then we skip incrementing `iter.start` and return `None`.
    // CHECK: br i1 %[[EMPTY_CHK]], label %[[RANGE_NEXT]], label %[[RET:.+]]

    // CHECK: [[RANGE_NEXT]]:
    // CHECK: %[[ITER_START:.+]] = phi i32 [ %[[START]], %start ], [ %[[ORIG_START]], %[[CLONE]] ]
    // CHECK: %[[ITER_START_INC:.+]] = add nuw i32 %[[ITER_START]], 1
    // CHECK: store i32 %[[ITER_START_INC]], ptr %[[ITER_STARTP]], align 4
    // CHECK: br label %[[RET]]

    // CHECK: [[RET]]:
    //  VALUE doesn't need to be anything in particular when coming from CLONE,
    //  since the option is `None` in that case, but as of writing this test it is `orig.start`
    // CHECK: %[[VALUE:.+]] = phi i32 [ %[[ORIG_START]], %[[CLONE]] ], [ %[[ITER_START]], %[[RANGE_NEXT]] ]
    // CHECK: %[[DISCRIMINANT:.+]] = phi i32 [ 0, %[[CLONE]] ], [ 1, %[[RANGE_NEXT]] ]
    // CHECK: %[[R1:.+]] = insertvalue { i32, i32 } poison, i32 %[[DISCRIMINANT]], 0
    // CHECK: %[[R2:.+]] = insertvalue { i32, i32 } %[[R1]], i32 %[[VALUE]], 1
    // CHECK: ret { i32, i32 } %[[R2]]
    it.next()
}
