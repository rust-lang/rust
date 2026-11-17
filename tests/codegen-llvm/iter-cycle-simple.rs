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
    // CHECK: %[[CYCLE_INNER_TAG:.+]] = load i32, ptr %[[CYCLE]], align 4
    // CHECK: %[[CYCLE_INNER_DISCRIMINANT:.+]] = trunc nuw i32 %[[CYCLE_INNER_TAG]] to i1
    // CHECK: br i1 %[[CYCLE_INNER_DISCRIMINANT]], label %[[RANGE_NEXT:.+]], label %[[RET:.+]]

    // CHECK: [[RANGE_NEXT]]:
    // CHECK: %[[ITER_STARTP:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 12
    // CHECK: %[[ITER_ENDP:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 16
    // CHECK: %[[START:.+]] = load i32, ptr %[[ITER_STARTP]], align 4
    // CHECK: %[[END:.+]] = load i32, ptr %[[ITER_ENDP]], align 4
    // CHECK: %[[CMP:.+]] = icmp ult i32 %[[START]], %[[END]]
    //  if `iter` is empty, we clone `orig` over it, otherwise we increment `iter.start`
    // CHECK: br i1 %[[CMP]], label %[[RANGE_NEXT_INC:.+]], label %[[CLONE_THEN_RANGE_NEXT:.+]]

    // CHECK: [[RANGE_NEXT_INC]]:
    // CHECK: %[[ITER_START_INC:.+]] = add nuw i32 %[[START]], 1
    // CHECK: store i32 %[[ITER_START_INC]], ptr %[[ITER_STARTP]], align 4
    // CHECK: br label %[[RET]]

    // CHECK: [[CLONE_THEN_RANGE_NEXT]]:
    // CHECK: %[[ORIG_STARTP:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 4
    // CHECK: %[[ORIG_START:.+]] = load i32, ptr %[[ORIG_STARTP]], align 4
    // CHECK: %[[ORIG_ENDP:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 8
    // CHECK: %[[ORIG_END:.+]] = load i32, ptr %[[ORIG_ENDP]], align 4
    // CHECK: store i32 %[[ORIG_START]], ptr %[[ITER_STARTP]], align 4
    // CHECK: store i32 %[[ORIG_END]], ptr %[[ITER_ENDP]], align 4
    // CHECK: %[[EMPTY_CHK:.+]] = icmp ult i32 %[[ORIG_START]], %[[ORIG_END]]
    //  if the `orig` is empty, then we write `CycleInner::Exhausted` to `self` and return `None`.
    // CHECK: br i1 %[[EMPTY_CHK]], label %[[RANGE_NEXT_INC_2:.+]], label %[[EXHAUST:.+]]

    // CHECK: [[RANGE_NEXT_INC_2]]:
    // CHECK: %[[ITER_START_INC_2:.+]] = add nuw i32 %[[ORIG_START]], 1
    // CHECK: store i32 %[[ITER_START_INC_2]], ptr %[[ITER_STARTP]], align 4
    // CHECK: br label %[[RET]]

    // CHECK: [[EXHAUST]]:
    // CHECK: store i32 0, ptr %[[CYCLE]], align 4
    // CHECK: br label %[[RET]]

    // CHECK: [[RET]]:
    //  VALUE doesn't need to be anything in particular when coming from EXHAUST or start,
    //  since the option is `None` in that case, but as of writing this test it is
    //  `orig.start` when coming from EXHAUST and undef when coming from start.
    // CHECK: %[[VALUE:.+]] = phi i32 [ %[[START]], %[[RANGE_NEXT_INC]] ], [ undef, %start ], [ %[[ORIG_START]], %[[EXHAUST]] ], [ %[[ORIG_START]], %[[RANGE_NEXT_INC_2]] ]
    // CHECK: %[[TAG:.+]] = phi i32 [ 1, %[[RANGE_NEXT_INC]] ], [ 0, %start ], [ 0, %[[EXHAUST]] ], [ 1, %[[RANGE_NEXT_INC_2]] ]
    // CHECK: %[[R1:.+]] = insertvalue { i32, i32 } poison, i32 %[[TAG]], 0
    // CHECK: %[[R2:.+]] = insertvalue { i32, i32 } %[[R1]], i32 %[[VALUE]], 1
    // CHECK: ret { i32, i32 } %[[R2]]
    it.next()
}
