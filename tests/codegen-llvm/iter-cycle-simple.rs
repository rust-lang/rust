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
    // CHECK-NEXT: %[[CYCLE_TAG:.+]] = load i32, ptr %[[CYCLE]], align 4
    //  0 == CycleInner::Running { iter: None, .. } // unpolled
    //  1(default branch) == CycleInner::Running { iter: Some(_), .. }
    //  2 == CycleInner::Exhausted
    // CHECK-NEXT: switch i32 %[[CYCLE_TAG]], label %[[RANGE_NEXT:.+]] [
    // CHECK-NEXT: i32 2, label %[[RET:.+]]
    // CHECK-NEXT: i32 0, label %[[INIT_CLONE_RANGE_NEXT:.+]]
    // CHECK-NEXT: ]

    // CHECK-EMPTY:

    // CHECK-NEXT: [[RANGE_NEXT]]:
    // CHECK-NEXT: %[[ITER_STARTP:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 4
    // CHECK-NEXT: %[[ITER_ENDP:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 8
    // CHECK: %[[START:.+]] = load i32, ptr %[[ITER_STARTP]], align 4
    // CHECK-NEXT: %[[END:.+]] = load i32, ptr %[[ITER_ENDP]], align 4
    // CHECK-NEXT: %[[CMP:.+]] = icmp ult i32 %[[START]], %[[END]]
    //  if `iter` is empty, we clone `orig` over it, otherwise we increment `iter.start`
    // CHECK-NEXT: br i1 %[[CMP]], label %[[RANGE_NEXT_INC:.+]], label %[[CLONE_RANGE_NEXT:.+]]

    // CHECK-EMPTY:

    // CHECK-NEXT: [[INIT_CLONE_RANGE_NEXT]]:
    // CHECK-NEXT: %[[ORIG_STARTP:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 12
    // CHECK-NEXT: %[[ORIG_START:.+]] = load i32, ptr %[[ORIG_STARTP]], align 4
    // CHECK-NEXT: %[[ORIG_ENDP:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 16
    // CHECK-NEXT: %[[ORIG_END:.+]] = load i32, ptr %[[ORIG_ENDP]], align 4
    // CHECK: store i32 1, ptr %[[CYCLE]], align 4
    // CHECK-NEXT: %[[ITER_STARTP_2:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 4
    // CHECK-NEXT: store i32 %[[ORIG_START]], ptr %[[ITER_STARTP_2]], align 4
    // CHECK-NEXT: %[[ITER_ENDP_2:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 8
    // CHECK-NEXT: store i32 %[[ORIG_END]], ptr %[[ITER_ENDP_2]], align 4
    // CHECK-NEXT: %[[EMPTY_CHK:.+]] = icmp ult i32 %[[ORIG_START]], %[[ORIG_END]]
    //  if the `orig` is empty, then we write `CycleInner::Exhausted` to `self` and return `None`.
    // CHECK-NEXT: br i1 %[[EMPTY_CHK]], label %[[INIT_CLONE_RANGE_NEXT_INC:.+]], label %[[INIT_CLONE_EXHAUST:.+]]

    // CHECK-EMPTY:

    // CHECK-NEXT: [[INIT_CLONE_RANGE_NEXT_INC]]:
    // CHECK-NEXT: %[[INC1:.+]] = add nuw i32 %[[ORIG_START]], 1
    // CHECK-NEXT: store i32 %[[INC1]], ptr %[[ITER_STARTP_2]], align 4
    // CHECK-NEXT: br label %[[RET]]

    // CHECK-EMPTY:

    // CHECK-NEXT: [[INIT_CLONE_EXHAUST]]:
    // CHECK-NEXT: store i32 2, ptr %[[CYCLE]], align 4
    // CHECK-NEXT: br label %[[RET]]

    // CHECK-EMPTY:

    // CHECK-NEXT: [[RANGE_NEXT_INC]]:
    // CHECK-NEXT: %[[INC2:.+]] = add nuw i32 %[[START]], 1
    // CHECK-NEXT: store i32 %[[INC2]], ptr %[[ITER_STARTP]], align 4
    // CHECK-NEXT: br label %[[RET]]

    // CHECK-EMPTY:

    // CHECK-NEXT: [[CLONE_RANGE_NEXT]]:
    // CHECK-NEXT: %[[ORIG_STARTP_2:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 12
    // CHECK-NEXT: %[[ORIG_START_2:.+]] = load i32, ptr %[[ORIG_STARTP_2]], align 4
    // CHECK-NEXT: %[[ORIG_ENDP_2:.+]] = getelementptr inbounds nuw i8, ptr %[[CYCLE]], i64 16
    // CHECK-NEXT: %[[ORIG_END_2:.+]] = load i32, ptr %[[ORIG_ENDP_2]], align 4
    // CHECK-NEXT: store i32 %[[ORIG_START_2]], ptr %[[ITER_STARTP]], align 4
    // CHECK-NEXT: store i32 %[[ORIG_END_2]], ptr %[[ITER_ENDP]], align 4
    // CHECK-NEXT: %[[EMPTY_CHK_2:.+]] = icmp ult i32 %[[ORIG_START_2]], %[[ORIG_END_2]]
    //  if the `orig` is empty, then we write `CycleInner::Exhausted` to `self` and return `None`.
    // CHECK-NEXT: br i1 %[[EMPTY_CHK_2]], label %[[CLONE_RANGE_NEXT_INC:.+]], label %[[EXHAUST:.+]]

    // CHECK-EMPTY:

    // CHECK-NEXT: [[CLONE_RANGE_NEXT_INC]]:
    // CHECK-NEXT: %[[ITER_START_INC:.+]] = add nuw i32 %[[ORIG_START_2]], 1
    // CHECK-NEXT: store i32 %[[ITER_START_INC]], ptr %[[ITER_STARTP]], align 4
    // CHECK-NEXT: br label %[[RET]]

    // CHECK-EMPTY:

    // CHECK-NEXT: [[EXHAUST]]:
    // CHECK-NEXT: store i32 2, ptr %[[CYCLE]], align 4
    // CHECK-NEXT: br label %[[RET]]

    // CHECK-EMPTY:

    // CHECK-NEXT: [[RET]]:
    //  VALUE doesn't need to be anything in particular when coming from EXHAUST or start,
    //  since the option is `None` in that case, but as of writing this test it is
    //  `orig.start` when coming from EXHAUST and undef when coming from start.
    // CHECK-NEXT: %[[VALUE:.+]] = phi i32 [ %[[START]], %[[RANGE_NEXT_INC]] ], [ undef, %start ], [ %[[ORIG_START]], %[[INIT_CLONE_RANGE_NEXT_INC]]  ], [ undef, %[[INIT_CLONE_EXHAUST]] ], [ %[[ORIG_START_2]], %[[EXHAUST]] ], [ %[[ORIG_START_2]], %[[CLONE_RANGE_NEXT_INC]] ]
    // CHECK-NEXT: %[[TAG:.+]] = phi i32 [ 1, %[[RANGE_NEXT_INC]] ], [ 0, %start ], [ 1, %[[INIT_CLONE_RANGE_NEXT_INC]]  ], [ 0, %[[INIT_CLONE_EXHAUST]] ], [ 0, %[[EXHAUST]] ], [ 1, %[[CLONE_RANGE_NEXT_INC]] ]
    // CHECK-NEXT: %[[R1:.+]] = insertvalue { i32, i32 } poison, i32 %[[TAG]], 0
    // CHECK-NEXT: %[[R2:.+]] = insertvalue { i32, i32 } %[[R1]], i32 %[[VALUE]], 1
    // CHECK-NEXT: ret { i32, i32 } %[[R2]]
    it.next()
}
