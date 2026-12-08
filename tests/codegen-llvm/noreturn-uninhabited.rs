//@ compile-flags: -g -C no-prepopulate-passes

//@ revisions: is-windows not-windows
//@[is-windows] only-windows
//@[not-windows] ignore-windows

#![crate_type = "lib"]

#[derive(Clone, Copy)]
pub enum EmptyEnum {}

#[no_mangle]
pub fn empty(x: &EmptyEnum) -> EmptyEnum {
    // CHECK: @empty({{.*}}) unnamed_addr #[[IDX:[0-1]]]
    // CHECK-NOT: ret void
    // not-windows: call void @llvm.trap()
    // is-windows: ; call core::os::windows::crash_impl
    // is-windows-NEXT: call {{.*}}crash_impl()
    // CHECK: unreachable
    *x
}

pub struct Foo(String, EmptyEnum);

#[no_mangle]
pub fn foo(x: String, y: &EmptyEnum) -> Foo {
    // CHECK: @foo({{.*}}) unnamed_addr #[[IDX]]
    // CHECK-NOT: ret %Foo
    // not-windows: call void @llvm.trap()
    // is-windows: ; call core::os::windows::crash_impl
    // is-windows-NEXT: call {{.*}}crash_impl()
    // CHECK: unreachable
    Foo(x, *y)
}

// CHECK: attributes #[[IDX]] = {{{.*}} noreturn {{.*}}}

// CHECK: DISubprogram(name: "empty", {{.*}} DIFlagNoReturn
// CHECK: DISubprogram(name: "foo", {{.*}} DIFlagNoReturn
