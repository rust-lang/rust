//@ compile-flags: -Ctarget-feature=+avx512f -Ctarget-cpu=ivybridge -Ztune-cpu=znvers4
//@ only-x86_64

// target-cpu etc. should also apply to the entry function (cf. entry-wrapper-global-attrs.rs)

#![crate_type = "bin"]

// CHECK-LABEL: define {{.*}} @main(
// CHECK-SAME: [[MAIN_ATTRS:#[0-9]+]]

// CHECK: attributes [[MAIN_ATTRS]] =
// CHECK-SAME: "target-cpu"="ivybridge"
// CHECK-SAME: "target-features"="{{.*}},+avx512f,
// CHECK-SAME: "tune-cpu"="znvers4"

fn main() {}
