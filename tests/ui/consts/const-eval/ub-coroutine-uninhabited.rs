// Check that const validation rejects a coroutine whose captured upvar has an uninhabited type
// under both layout styles, even when the discriminant selects a variant without fields.
//@ revisions: classic captures_only
//@ [classic] compile-flags: -Z pack-coroutine-layout=classic
//@ [captures_only] compile-flags: -Z pack-coroutine-layout=captures-only
//[captures_only]~? WARN `-Z pack-coroutine-layout=captures-only` is incomplete and futures may malfunction
//@ normalize-stderr: "\(size: \d+, align: \d+\)" -> "(size: $$SIZE, align: $$ALIGN)"
//@ normalize-stderr: "(01 )+ *│.*" -> "HEX_DUMP"
//@ dont-require-annotations: NOTE

#![crate_type = "lib"]
#![feature(coroutines, coroutine_trait, type_alias_impl_trait)]

use std::mem::{ManuallyDrop, size_of, transmute};
use std::ops::Coroutine;

enum Void {}

type Coro = impl Coroutine;

#[define_opaque(Coro)]
fn make(v: &'static Void) -> Coro {
    #[coroutine]
    move || {
        let _ = v;
        yield;
    }
}

const C1: ManuallyDrop<Coro> =
    //~^ ERROR encountered a coroutine capturing uninhabited type `&Void`
    ManuallyDrop::new(unsafe { transmute([usize::from_ne_bytes([1; size_of::<usize>()]); 2]) });
