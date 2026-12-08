#![no_std]

#[unsafe(no_mangle)]
pub fn panic_noarg() {
    // CHECK-LABEL: @panic_noarg(
    // CHECK-NEXT: start:
    // not-windows-NEXT: tail call void @llvm.trap()
    // is-windows-NEXT: tail call void asm
    panic!();
}

#[unsafe(no_mangle)]
pub fn panic_str() {
    // CHECK-LABEL: @panic_str(
    // CHECK-NEXT: start:
    // not-windows-NEXT: tail call void @llvm.trap()
    // is-windows-NEXT: tail call void asm
    panic!("ouch");
}

#[unsafe(no_mangle)]
pub fn bounds_check(x: &[u8], idx: usize) -> &u8 {
    // CHECK-LABEL: @bounds_check(
    // CHECK-NEXT: start:
    // CHECK-NEXT: icmp ult
    // CHECK-NEXT: br i1
    // CHECK: bb1:
    // CHECK-NEXT: getelementptr inbounds nuw i8
    // CHECK-NEXT: ret ptr
    // CHECK: panic:
    // not-windows-NEXT: tail call void @llvm.trap()
    // is-windows-NEXT: tail call void asm
    &x[idx]
}

#[unsafe(no_mangle)]
pub fn str_bounds_check(x: &str, idx: usize) -> &str {
    // CHECK-LABEL: @str_bounds_check(
    // CHECK-NOT: call
    // not-windows: tail call void @llvm.trap()
    // is-windows: tail call void asm
    // CHECK-NOT: call
    &x[idx..]
}

#[unsafe(no_mangle)]
pub fn unsigned_integer_div(x: u16, y: u16) -> u16 {
    // CHECK-LABEL: @unsigned_integer_div(
    // CHECK-NEXT: start:
    // CHECK-NEXT: icmp eq i16
    // CHECK-NEXT: br i1
    // CHECK: bb1:
    // CHECK-NEXT: udiv i16
    // CHECK-NEXT: ret i16
    // CHECK: panic:
    // not-windows-NEXT: tail call void @llvm.trap()
    // is-windows-NEXT: tail call void asm
    x / y
}

#[unsafe(no_mangle)]
pub fn refcell_already_borrowed() {
    // CHECK-LABEL: @refcell_already_borrowed(
    // CHECK-NOT: call
    // not-windows: tail call void @llvm.trap()
    // is-windows: tail call void asm
    // CHECK-NOT: call
    let r = core::cell::RefCell::new(0u8);
    let _guard = r.borrow_mut();
    r.borrow_mut();
}
