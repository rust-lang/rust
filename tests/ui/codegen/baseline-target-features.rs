// This test is built with the `target-features` optimisation remark which causes LLVM to print out
// a list of features enabled on each function during codegen, after all sources of features are
// considered and any feature dependencies expanded. The main aim is to catch unintended changes to
// targets' baseline ISAs, as bumping the hardware required for a target is a breaking change.
//
// This test is likely to cause some false positives during LLVM upgrades. Any new or removed
// features should be investigated by looking at why it was added to that architecture's backend in
// LLVM. New tuning features or features that have been split can likely be safely blessed. Newly
// enabled ISA features should not be ignored as they can be a breaking change.
//
// If supported LLVM versions report different feature sets, add a new revision and gate the
// revisions on the different LLVM versions.

//@ build-pass
//@ min-llvm-version: 24
//@ no-pass-override (LLVM remarks are produced during codegen)
//@ ignore-backends: gcc cranelift
//@ add-minicore
//@ dont-require-annotations: NOTE

//@ revisions: aarch64_apple_darwin aarch64_pc_windows_msvc aarch64_unknown_linux_gnu
//@ revisions: i686_pc_windows_msvc i686_unknown_linux_gnu
//@ revisions: x86_64_pc_windows_gnu x86_64_pc_windows_msvc x86_64_unknown_linux_gnu

//@ compile-flags: -Cdebuginfo=1 -Cremark=target-features

//@ [aarch64_apple_darwin] compile-flags: --target=aarch64-apple-darwin
//@ [aarch64_apple_darwin] needs-llvm-components: aarch64
//@ [aarch64_pc_windows_msvc] compile-flags: --target=aarch64-pc-windows-msvc
//@ [aarch64_pc_windows_msvc] needs-llvm-components: aarch64
//@ [aarch64_unknown_linux_gnu] compile-flags: --target=aarch64-unknown-linux-gnu
//@ [aarch64_unknown_linux_gnu] needs-llvm-components: aarch64
//@ [i686_pc_windows_msvc] compile-flags: --target=i686-pc-windows-msvc
//@ [i686_pc_windows_msvc] needs-llvm-components: x86
//@ [i686_unknown_linux_gnu] compile-flags: --target=i686-unknown-linux-gnu
//@ [i686_unknown_linux_gnu] needs-llvm-components: x86
//@ [x86_64_pc_windows_gnu] compile-flags: --target=x86_64-pc-windows-gnu
//@ [x86_64_pc_windows_gnu] needs-llvm-components: x86
//@ [x86_64_pc_windows_msvc] compile-flags: --target=x86_64-pc-windows-msvc
//@ [x86_64_pc_windows_msvc] needs-llvm-components: x86
//@ [x86_64_unknown_linux_gnu] compile-flags: --target=x86_64-unknown-linux-gnu
//@ [x86_64_unknown_linux_gnu] needs-llvm-components: x86

#![crate_type = "lib"]
#![feature(no_core)]
#![no_core]

extern crate minicore;

#[no_mangle]
pub extern "C" fn default_features() {}
