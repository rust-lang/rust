//@ revisions: O2 S Z
//@[O2] compile-flags: -Copt-level=2
//@[S] compile-flags: -Copt-level=s
//@[Z] compile-flags: -Copt-level=z
//@ compile-flags: -Cforce-frame-pointers=on -Zsanitizer=address -Ctarget-feature=-crt-static
//@ needs-sanitizer-address
//@ ignore-s390x force-frame-pointers maps to backchain instead

// rustc flags that add function attributes to *all* functions (by default) should also affect the
// entry wrapper (C main function). We exercise a few mostly-target-independent attributes here. See
// also entry-wrapper-target-cpu-features.rs.

#![crate_type = "bin"]

// CHECK-LABEL: define {{.*}} @main(
// CHECK-SAME: [[MAIN_ATTRS:#[0-9]+]]

// CHECK: attributes [[MAIN_ATTRS]] =

// O2-NOT: optsize
// O2-NOT: minsize

// S-NOT: minsize
// S-SAME: optsize

// Z-SAME: minsize
// Z-SAME: optsize

// CHECK-SAME: sanitize_address
// CHECK-SAME: "frame-pointer"="all"

fn main() {}
