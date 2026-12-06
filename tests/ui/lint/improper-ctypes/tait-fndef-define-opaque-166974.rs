//@ check-pass
//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver

// Regression test for <https://github.com/rust-lang/rust/issues/166974>.
// Defining a TAIT or ITIAT inside an `extern "C" fn` via `#[define_opaque]`
// must not reveal the hidden type during `improper_ctypes_definitions` checks
// under `-Znext-solver`.

#![feature(type_alias_impl_trait, impl_trait_in_assoc_type)]
#![warn(improper_ctypes_definitions)]
#![allow(dead_code)]

fn bar() {}

type F = impl Fn();
type ClosureTait = impl Fn();
type Alias = F;
type CopyTait = impl Copy;
type PtrTait = impl Sized;

#[repr(C)]
struct Wrap(F);

#[repr(transparent)]
struct TransWrap(F);

#[repr(transparent)]
struct TransPtr(PtrTait);

#[define_opaque(F)]
extern "C" fn direct_ret() -> F {
    //~^ WARN `extern` fn uses type `F`, which is not FFI-safe
    bar
}

#[define_opaque(F)]
extern "C" fn direct_arg(_: F) {
    //~^ WARN `extern` fn uses type `F`, which is not FFI-safe
    let _: F = bar;
}

#[define_opaque(ClosureTait)]
extern "C" fn closure_ret() -> ClosureTait {
    //~^ WARN `extern` fn uses type `ClosureTait`, which is not FFI-safe
    || {}
}

#[define_opaque(F)]
extern "C" fn repr_c_wrap() -> Wrap {
    //~^ WARN `extern` fn uses type `F`, which is not FFI-safe
    Wrap(bar)
}

#[define_opaque(F)]
extern "C" fn repr_transparent_wrap() -> TransWrap {
    //~^ WARN `extern` fn uses type `F`, which is not FFI-safe
    TransWrap(bar)
}

#[define_opaque(F)]
extern "C" fn option_f() -> Option<F> {
    //~^ WARN `extern` fn uses type `F`, which is not FFI-safe
    Some(bar)
}

#[define_opaque(F)]
extern "C" fn tuple_f() -> (F, u8) {
    //~^ WARN `extern` fn uses type `F`, which is not FFI-safe
    (bar, 0)
}

#[define_opaque(F)]
extern "C" fn nested_alias() -> Alias {
    //~^ WARN `extern` fn uses type `F`, which is not FFI-safe
    bar
}

#[define_opaque(F)]
fn fn_ptr_in_rust() -> extern "C" fn() -> F {
    //~^ WARN `extern` fn uses type `F`, which is not FFI-safe
    let _: F = bar;
    direct_ret
}

#[define_opaque(CopyTait)]
extern "C" fn copy_ret() -> CopyTait {
    //~^ WARN `extern` fn uses type `CopyTait`, which is not FFI-safe
    42i32
}

trait Trait {
    type Assoc: Fn();
    extern "C" fn method() -> Self::Assoc;
}

struct S;

impl Trait for S {
    type Assoc = impl Fn();

    extern "C" fn method() -> Self::Assoc {
        //~^ WARN `extern` fn uses type `<S as Trait>::Assoc`, which is not FFI-safe
        bar
    }
}

#[define_opaque(PtrTait)]
extern "C" fn option_transparent_ptr() -> Option<TransPtr> {
    //~^ WARN `extern` fn uses type `Option<TransPtr>`, which is not FFI-safe
    let _: PtrTait = &0u8;
    None
}

fn main() {}
