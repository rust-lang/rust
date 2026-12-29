//@ test-mir-pass: ElaborateDrops
//@ needs-unwind

pub struct HasDrop;
impl Drop for HasDrop {
    fn drop(&mut self) {}
}

fn opaque() -> impl Sized {}

// EMIT_MIR no_spurious_drop_after_opaque.no_spurious_drop_after_opaque.ElaborateDrops.diff
pub fn no_spurious_drop_after_opaque() {
    // This function should have zero drop terminators anywhere!
    // `opaque` is !needs_drop, and so RemoveUnneededDrops should erase it.
    // `no_drop_flag_plz` is moved to `std::mem::drop()`, and there is no panicking
    // control flow path with a live `no_drop_flag_plz`

    // CHECK-LABEL: fn no_spurious_drop_after_opaque(
    // CHECK-NOT: : bool;
    // CHECK-NOT: drop(
    // CHECK: std::mem::drop::<HasDrop>(
    // CHECK-NOT: drop(
    let opaque = opaque();
    let no_drop_flag_plz = HasDrop;
    let _ = { opaque };
    drop(no_drop_flag_plz);
}
