# `ptrauth_c_discriminator`

The tracking issue for this feature is: [#148640]

[#148640]: https://github.com/rust-lang/rust/issues/148640

------------------------

The `ptrauth_c_discriminator` feature allows setting the pointer authentication discriminator of a
code address held in a static, on targets with function pointer type discrimination (see [the
`aarch64-unknown-linux-pauthtest` target][pauthtest]).

[pauthtest]: ../../rustc/platform-support/aarch64-unknown-linux-pauthtest.html

Rust signs a function pointer with the discriminator of the function it points to. C signs a code
address with the discriminator of the type of the slot holding it. For example 0 for a `void *`. For
a slot in a static whose type differs from the function's type,
`#[rustc_ptrauth_c_discriminator(N)]` makes the static's initializer sign the code address in that
slot with `N`. It can be placed on:

- a field, it applies to that field in every static whose type contains it;
- a static, it applies to the static itself, which must be a pointer, a pointer-sized integer, or an
  array of them.

Note: only the static's initializer is affected, and only its own allocation, fields inside enums
are excluded. A code address behind a reference lives in another allocation. The offset of a field
inside an enum depends on the variant. Those two cases keep the discriminator of its function:
convert it with `core::intrinsics::ptrauth_c_cast` instead.

Without function pointer type discrimination, the attribute has no effect.

## Examples

```rust
#![feature(ptrauth_c_discriminator)]

use std::ffi::c_void;

extern "C" fn callback(x: i32) -> i32 {
    x
}

// A table passed to C, which reads `handler` as a `void *`.
#[repr(C)]
pub struct Entry {
    pub id: u32,
    #[rustc_ptrauth_c_discriminator(0)]
    pub handler: *const c_void,
}

pub static mut ENTRIES: [Entry; 1] = [Entry { id: 1, handler: callback as *const c_void }];

// A static that is itself a `void *`.
#[rustc_ptrauth_c_discriminator(0)]
pub static mut CALLBACK: *const c_void = callback as *const c_void;

fn main() {}
```
