//@ compile-flags: -g -C no-prepopulate-passes

#![crate_type = "lib"]

#[no_mangle]
pub fn foo() -> ! {
    // CHECK: @foo() unnamed_addr #[[IDX:[0-1]]]
    loop {}
}

pub enum EmptyEnum {}

#[no_mangle]
pub fn bar() -> EmptyEnum {
    // CHECK: @bar() unnamed_addr #[[IDX]]
    loop {}
}

// CHECK: attributes #[[IDX]] = {{{.*}} noreturn {{.*}}}

// CHECK: DISubprogram(name: "foo", {{.*}} DIFlagNoReturn
// CHECK: DISubprogram(name: "bar", {{.*}} DIFlagNoReturn
