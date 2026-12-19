//! Typed wrapper around variadic `libc::syscall`.
//!
//! `libc::syscall(long number, ...)` extracts each variadic argument with
//! `va_arg(ap, long)`. Because C's default argument promotions do not widen
//! 32-bit `c_int`/`c_uint` to `c_long`, passing 32-bit integers directly is a
//! variadic type mismatch on LP64 targets and shifts subsequent arguments on
//! targets whose varargs ABI packs arguments at their actual type sizes (such
//! as `wasm64`).
//!
//! All raw syscalls in `std` should go through [`raw_syscall!`] (enforced by
//! `tidy`) so narrow integers are widened in one place.

/// Converts a raw syscall argument into the type passed to variadic
/// `libc::syscall`.
///
/// - `i32` / `u32` widen to `libc::c_long` / `libc::c_ulong` (sign-extending
///   signed values such as `AT_FDCWD` and zero-extending unsigned flags/masks).
/// - Pointers pass through unchanged to preserve provenance and avoid
///   pointer-to-integer casts.
/// - `i64` / `u64` / `isize` / `usize` pass through unchanged so 64-bit
///   parameters (such as `off64_t`) are never truncated on 32-bit targets.
#[doc(hidden)]
pub(crate) trait SyscallArg {
    type Abi;
    fn into_abi(self) -> Self::Abi;
}

impl SyscallArg for i32 {
    type Abi = libc::c_long;
    #[inline]
    fn into_abi(self) -> Self::Abi {
        self as libc::c_long
    }
}

impl SyscallArg for u32 {
    type Abi = libc::c_ulong;
    #[inline]
    fn into_abi(self) -> Self::Abi {
        self as libc::c_ulong
    }
}

impl SyscallArg for i64 {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

impl SyscallArg for u64 {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

impl SyscallArg for isize {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

impl SyscallArg for usize {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

impl<T> SyscallArg for *const T {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

impl<T> SyscallArg for *mut T {
    type Abi = Self;
    #[inline]
    fn into_abi(self) -> Self {
        self
    }
}

/// Invokes `libc::syscall`, automatically widening 32-bit integer arguments to
/// `c_long`/`c_ulong` via [`SyscallArg`].
pub(crate) macro raw_syscall {
    ($nr:expr $(, $arg:expr)* $(,)?) => {
        libc::syscall($nr, $(SyscallArg::into_abi($arg)),*)
    }
}
