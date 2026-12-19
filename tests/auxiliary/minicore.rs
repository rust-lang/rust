//! Auxiliary `minicore` prelude which stubs out `core` items for `no_core` tests that need to work
//! in cross-compilation scenarios where no `core` is available (that don't want nor need to
//! `-Zbuild-std`).
//!
//! # Important notes
//!
//! - `minicore` is **only** intended for `core` items, and the stubs should match the actual `core`
//!   items. For identical error output, any `diagnostic` attributes (e.g. `on_unimplemented`)
//!   should also be replicated here.
//! - Be careful of adding new features and things that are only available for a subset of targets.
//! - `Sync` is only provided such that the minimal set of impls required by tests is met (not
//!   exhaustive covering of all possible function pointer signatures).
//!

//! # References
//!
//! This is partially adapted from `rustc_codegen_cranelift`:
//! <https://github.com/rust-lang/rust/blob/c0b5cc9003f6464c11ae1c0662c6a7e06f6f5cab/compiler/rustc_codegen_cranelift/example/mini_core.rs>.
// ignore-tidy-file-linelength

#![feature(
    no_core,
    intrinsics,
    lang_items,
    adt_const_params,
    auto_traits,
    forced_keywords,
    freeze_impls,
    negative_impls,
    rustc_attrs,
    decl_macro,
    allow_internal_unstable,
    f16,
    f16b,
    cfg_target_has_reliable_f16b,
    f128,
    repr_simd,
    transparent_unions,
    asm_experimental_arch,
    unboxed_closures,
    cfg_c_types
)]
#![allow(unused, improper_ctypes_definitions, internal_features, non_camel_case_types)]
#![no_std]
#![no_core]

// `core` has some exotic `marker_impls!` macro for handling the with-generics cases, but for our
// purposes, just use a simple macro_rules macro.
macro_rules! impl_marker_trait {
    ($Trait:ident => [$( $ty:ident ),* $(,)?] ) => {
        $( impl $Trait for $ty {} )*
    }
}

#[lang = "pointee_sized"]
#[diagnostic::on_unimplemented(
    message = "values of type `{Self}` may or may not have a size",
    label = "may or may not have a known size"
)]
pub trait PointeeSized {}

#[lang = "meta_sized"]
#[diagnostic::on_unimplemented(
    message = "the size for values of type `{Self}` cannot be known",
    label = "doesn't have a known size"
)]
pub trait MetaSized: PointeeSized {}

#[lang = "sized"]
#[diagnostic::on_unimplemented(
    message = "the size for values of type `{Self}` cannot be known at compilation time",
    label = "doesn't have a size known at compile-time"
)]
pub trait Sized: MetaSized {}

#[lang = "destruct"]
#[diagnostic::on_unimplemented(message = "can't drop `{Self}`")]
pub trait Destruct: PointeeSized {}

#[lang = "legacy_receiver"]
pub trait LegacyReceiver {}
impl<T: PointeeSized> LegacyReceiver for &T {}
impl<T: PointeeSized> LegacyReceiver for &mut T {}

#[lang = "copy"]
pub trait Copy: Sized {}

pub trait From<T>: Sized {
    fn from(value: T) -> Self;
}

#[lang = "bikeshed_guaranteed_no_drop"]
pub trait BikeshedGuaranteedNoDrop {}

#[lang = "freeze"]
pub unsafe auto trait Freeze {}

#[lang = "unsafe_unpin"]
pub unsafe auto trait UnsafeUnpin {}

#[lang = "unpin"]
#[diagnostic::on_unimplemented(
    note = "consider using the `pin!` macro\nconsider using `Box::pin` if you need to access the pinned value outside of the current scope",
    message = "`{Self}` cannot be unpinned"
)]
pub auto trait Unpin {}

impl_marker_trait!(
    Copy => [
        char, bool,
        isize, i8, i16, i32, i64, i128,
        usize, u8, u16, u32, u64, u128,
        f16, f32, f64, f128,
    ]
);
impl<'a, T: PointeeSized> Copy for &'a T {}
impl<T: PointeeSized> Copy for *const T {}
impl<T: PointeeSized> Copy for *mut T {}
impl<T: Copy, const N: usize> Copy for [T; N] {}

pub mod arch {
    #[cfg(target_arch = "powerpc")]
    pub mod powerpc {
        #[lang = "ppcf128"]
        pub struct ppcf128(u128);

        impl crate::Copy for ppcf128 {}
    }

    #[cfg(any(target_arch = "powerpc64"))]
    pub mod powerpc64 {
        #[lang = "ppcf128"]
        pub struct ppcf128(u128);

        impl crate::Copy for ppcf128 {}
    }

    #[cfg(target_arch = "x86")]
    pub mod x86 {
        // Public in minicore for testing purposes.
        #[lang = "x87_f80_raw"]
        pub struct x87_f80_raw {}

        #[lang = "x87_f80"]
        pub struct x87_f80(x87_f80_raw);

        impl crate::Copy for x87_f80_raw {}
        impl crate::Copy for x87_f80 {}
    }

    #[cfg(target_arch = "x86_64")]
    pub mod x86_64 {
        // Public in minicore for testing purposes.
        #[lang = "x87_f80_raw"]
        pub struct x87_f80_raw {}

        #[lang = "x87_f80"]
        pub struct x87_f80(x87_f80_raw);

        impl crate::Copy for x87_f80_raw {}
        impl crate::Copy for x87_f80 {}
    }
}

#[lang = "phantom_data"]
pub struct PhantomData<T: PointeeSized>;
impl<T: PointeeSized> Copy for PhantomData<T> {}

trait SizedTypeProperties: Sized {
    #[lang = "mem_size_const"]
    const SIZE: usize = mem::size_of::<Self>();

    #[lang = "mem_align_const"]
    const ALIGN: usize = mem::align_of::<Self>();
}
impl<T> SizedTypeProperties for T {}

pub enum Option<T> {
    None,
    Some(T),
}
impl<T: Copy> Copy for Option<T> {}

pub enum Result<T, E> {
    Ok(T),
    Err(E),
}
impl<T: Copy, E: Copy> Copy for Result<T, E> {}

#[lang = "manually_drop"]
#[repr(transparent)]
pub struct ManuallyDrop<T: PointeeSized> {
    value: T,
}
impl<T: Copy + PointeeSized> Copy for ManuallyDrop<T> {}

#[lang = "maybe_uninit"]
#[repr(transparent)]
pub union MaybeUninit<T> {
    uninit: (),
    value: ManuallyDrop<T>,
}

impl<T: Copy + PointeeSized> Copy for MaybeUninit<T> {}

impl<T> MaybeUninit<T> {
    pub const fn uninit() -> Self {
        Self { uninit: () }
    }

    pub const fn new(value: T) -> Self {
        Self { value: ManuallyDrop { value } }
    }
}

#[lang = "non_null"]
#[repr(transparent)]
#[rustc_nonnull_optimization_guaranteed]
pub struct NonNull<T: ?Sized> {
    pointer: pattern_type!(*const T is !null),
}
impl<T: ?Sized> Copy for NonNull<T> {}

#[repr(transparent)]
#[rustc_nonnull_optimization_guaranteed]
pub struct NonZero<T: ZeroablePrimitive>(T::NonZeroInner);

pub trait ZeroablePrimitive {
    type NonZeroInner;
}

macro_rules! define_valid_range_type {
    ($(
        $name:ident($int:ident is $pat:pat);
    )+) => {$(
        #[repr(transparent)]
        pub struct $name(pattern_type!($int is $pat));

        impl ZeroablePrimitive for $int {
            type NonZeroInner = $name;
        }
    )+};
}

define_valid_range_type! {
    NonZeroU8Inner(u8 is 1..=0xFF);
    NonZeroU16Inner(u16 is 1..=0xFFFF);
    NonZeroU32Inner(u32 is 1..=0xFFFF_FFFF);
    NonZeroU64Inner(u64 is 1..=0xFFFF_FFFF_FFFF_FFFF);

    NonZeroI8Inner(i8 is (-128..=-1 | 1..=0x7F));
    NonZeroI32Inner(i32 is (-0x8000_0000..=-1 | 1..=0x7FFF_FFFF));
}

pub struct Unique<T: ?Sized> {
    pub pointer: NonNull<T>,
    pub _marker: PhantomData<T>,
}

#[lang = "unsafe_cell"]
#[repr(transparent)]
pub struct UnsafeCell<T: PointeeSized> {
    value: T,
}
impl<T: PointeeSized> !Freeze for UnsafeCell<T> {}

#[lang = "tuple_trait"]
#[diagnostic::on_unimplemented(message = "`{Self}` is not a tuple")]
pub trait Tuple {}

#[rustc_builtin_macro]
pub macro asm("assembly template", $(operands,)* $(options($(option),*))?) {
    /* compiler built-in */
}
#[rustc_builtin_macro]
pub macro naked_asm("assembly template", $(operands,)* $(options($(option),*))?) {
    /* compiler built-in */
}
#[rustc_builtin_macro]
pub macro global_asm("assembly template", $(operands,)* $(options($(option),*))?) {
    /* compiler built-in */
}
#[rustc_builtin_macro]
pub macro cfg_select($($tt:tt)*) {
    /* compiler built-in */
}

#[rustc_builtin_macro]
#[macro_export]
macro_rules! concat {
    ($($e:expr),* $(,)?) => {
        /* compiler built-in */
    };
}
#[rustc_builtin_macro]
#[macro_export]
macro_rules! stringify {
    ($($t:tt)*) => {
        /* compiler built-in */
    };
}

#[rustc_builtin_macro]
#[macro_export]
macro_rules! compile_error {
    ($msg:expr $(,)?) => {{ /* compiler built-in */ }};
}

#[lang = "add"]
pub trait Add<Rhs = Self> {
    type Output;

    fn add(self, _: Rhs) -> Self::Output;
}

impl Add<isize> for isize {
    type Output = isize;

    fn add(self, other: isize) -> isize {
        7 // avoid needing to add all of the overflow handling and panic language items
    }
}

#[lang = "neg"]
pub trait Neg {
    type Output;

    fn neg(self) -> Self::Output;
}

impl Neg for isize {
    type Output = isize;

    fn neg(self) -> isize {
        loop {} // Dummy impl, not actually used
    }
}

impl Neg for i8 {
    type Output = i8;

    fn neg(self) -> i8 {
        loop {}
    }
}

impl Neg for i32 {
    type Output = i32;

    fn neg(self) -> i32 {
        loop {}
    }
}

#[lang = "sync"]
pub trait Sync {}
impl_marker_trait!(
    Sync => [
        char, bool,
        isize, i8, i16, i32, i64, i128,
        usize, u8, u16, u32, u64, u128,
        f16, f32, f64, f128,
    ]
);

impl Sync for () {}

impl<T, const N: usize> Sync for [T; N] {}
// Function pointers are treated as `Sync` to match real `core` behavior.
//
// Minicore provides only the minimal set of impls required by tests. Rather
// than exhaustively covering all possible function pointer signatures,
// additional impls should be added as needed.
impl<R> Sync for fn() -> R {}
impl<R> Sync for extern "C" fn() -> R {}
impl<R> Sync for unsafe extern "C" fn() -> R {}
impl<A, R> Sync for extern "C" fn(A) -> R {}
impl<A, R> Sync for unsafe extern "C" fn(A) -> R {}

#[lang = "drop_glue"]
fn drop_glue<T>(_: &mut T) {}

#[lang = "fn_once"]
pub trait FnOnce<Args: Tuple> {
    #[lang = "fn_once_output"]
    type Output;

    extern "rust-call" fn call_once(self, args: Args) -> Self::Output;
}

#[lang = "fn_mut"]
pub trait FnMut<Args: Tuple>: FnOnce<Args> {
    extern "rust-call" fn call_mut(&mut self, args: Args) -> Self::Output;
}

#[lang = "fn"]
pub trait Fn<Args: Tuple>: FnMut<Args> {
    extern "rust-call" fn call(&self, args: Args) -> Self::Output;
}

#[lang = "dispatch_from_dyn"]
trait DispatchFromDyn<T> {}

impl<'a, T: PointeeSized + Unsize<U>, U: PointeeSized> DispatchFromDyn<&'a U> for &'a T {}

#[lang = "unsize"]
trait Unsize<T: PointeeSized>: PointeeSized {}

#[lang = "coerce_unsized"]
pub trait CoerceUnsized<T: PointeeSized> {}

impl<'a, 'b: 'a, T: PointeeSized + Unsize<U>, U: PointeeSized> CoerceUnsized<&'a U> for &'b T {}

#[lang = "drop"]
trait Drop {
    fn drop(&mut self);
}

#[rustc_nounwind]
#[rustc_intrinsic]
pub const unsafe fn copy_nonoverlapping<T>(src: *const T, dst: *mut T, count: usize);

pub enum AtomicOrdering {
    Relaxed = 0,
    Release = 1,
    Acquire = 2,
    AcqRel = 3,
    SeqCst = 4,
}

impl ConstParamTy_ for AtomicOrdering {}

pub mod atomic {
    use super::{AtomicOrdering, Copy};

    #[rustc_nounwind]
    #[rustc_intrinsic]
    pub const unsafe fn atomic_load<T: Copy, const ORD: AtomicOrdering, const VOLATILE: bool>(
        src: *const T,
    ) -> T;

    #[rustc_nounwind]
    #[rustc_intrinsic]
    pub const unsafe fn atomic_store<T: Copy, const ORD: AtomicOrdering, const VOLATILE: bool>(
        dst: *mut T,
        val: T,
    );
}

pub mod mem {
    #[rustc_nounwind]
    #[rustc_intrinsic]
    pub const unsafe fn transmute<Src, Dst>(src: Src) -> Dst;

    #[rustc_nounwind]
    #[rustc_intrinsic]
    pub const fn size_of<T>() -> usize;
    #[rustc_nounwind]
    #[rustc_intrinsic]
    pub const fn align_of<T>() -> usize;
}

pub mod ptr {
    #[inline]
    #[rustc_diagnostic_item = "ptr_write_volatile"]
    pub unsafe fn write_volatile<T>(dst: *mut T, src: T) {
        #[rustc_intrinsic]
        pub unsafe fn volatile_store<T>(dst: *mut T, val: T);

        unsafe { volatile_store(dst, src) };
    }
}

pub mod hint {
    #[inline]
    pub fn black_box<T>(dummy: T) -> T {
        #[rustc_intrinsic]
        fn black_box<T>(dummy: T) -> T;

        unsafe { black_box(dummy) }
    }
}

pub mod num {
    use super::{Copy, From, mem};

    #[rustc_intrinsic]
    const unsafe fn unchecked_shl<T: Copy, U: Copy>(value: T, shift: U) -> T;

    #[cfg(target_has_reliable_f16b)]
    #[allow(non_camel_case_types)]
    #[lang = "f16b"]
    #[repr(transparent)]
    pub struct f16b(u16);

    #[cfg(target_has_reliable_f16b)]
    impl f16b {
        #[inline]
        pub const fn from_bits(bits: u16) -> Self {
            unsafe { mem::transmute(bits) }
        }

        #[inline]
        pub const fn to_bits(self) -> u16 {
            unsafe { mem::transmute(self) }
        }
    }

    #[cfg(target_has_reliable_f16b)]
    impl Copy for f16b {}

    #[cfg(target_has_reliable_f16b)]
    impl From<f16b> for f32 {
        #[inline]
        fn from(value: f16b) -> Self {
            unsafe { mem::transmute(unchecked_shl(value.to_bits() as u32, 16u32)) }
        }
    }

    #[repr(C)]
    #[lang = "complex"]
    pub struct Complex<T> {
        pub re: T,
        pub im: T,
    }

    impl<T: Copy> Copy for Complex<T> {}
}

#[lang = "c_void"]
#[repr(u8)]
pub enum c_void {
    __variant1,
    __variant2,
}

#[allow_internal_unstable(internal_syntax)]
pub macro pattern_type($($arg:tt)*) {
    k#pattern_type($($arg)*)
}

#[lang = "Ordering"]
#[repr(i8)]
pub enum Ordering {
    Less = -1,
    Equal = 0,
    Greater = 1,
}

impl Copy for Ordering {}

#[lang = "const_param_ty"]
#[diagnostic::on_unimplemented(message = "`{Self}` can't be used as a const parameter type")]
pub trait ConstParamTy_ {}

impl ConstParamTy_ for usize {}
impl ConstParamTy_ for u8 {}
impl ConstParamTy_ for u16 {}
impl ConstParamTy_ for u32 {}
impl ConstParamTy_ for u64 {}
impl ConstParamTy_ for u128 {}
impl ConstParamTy_ for isize {}
impl ConstParamTy_ for i8 {}
impl ConstParamTy_ for i16 {}
impl ConstParamTy_ for i32 {}
impl ConstParamTy_ for i64 {}
impl ConstParamTy_ for i128 {}
impl ConstParamTy_ for bool {}
impl ConstParamTy_ for char {}

pub enum SimdAlign {
    // These values must match the compiler's `SimdAlign` defined in
    // `rustc_middle/src/ty/consts/int.rs`!
    Unaligned = 0,
    Element = 1,
    Vector = 2,
}

impl ConstParamTy_ for SimdAlign {}

pub mod simd {
    use super::Copy;

    #[repr(simd)]
    pub struct Simd<T, const N: usize>(pub [T; N]);

    impl<T: Copy, const N: usize> Copy for Simd<T, N> {}

    impl<T, const N: usize> Simd<T, N> {
        pub fn from_array(arr: [T; N]) -> Self {
            Self(arr)
        }
    }

    pub type f16x2 = Simd<f16, 2>;
    pub type f16x4 = Simd<f16, 4>;
    pub type f16x8 = Simd<f16, 8>;
    pub type f16x16 = Simd<f16, 16>;
    pub type f16x32 = Simd<f16, 32>;

    pub type f32x2 = Simd<f32, 2>;
    pub type f32x4 = Simd<f32, 4>;
    pub type f32x8 = Simd<f32, 8>;
    pub type f32x16 = Simd<f32, 16>;
    pub type f32x32 = Simd<f32, 32>;

    pub type f64x1 = Simd<f64, 1>;
    pub type f64x2 = Simd<f64, 2>;
    pub type f64x4 = Simd<f64, 4>;
    pub type f64x8 = Simd<f64, 8>;

    pub type i8x8 = Simd<i8, 8>;
    pub type i8x16 = Simd<i8, 16>;
    pub type i8x32 = Simd<i8, 32>;
    pub type i8x64 = Simd<i8, 64>;

    pub type i16x2 = Simd<i16, 2>;
    pub type i16x4 = Simd<i16, 4>;
    pub type i16x8 = Simd<i16, 8>;
    pub type i16x16 = Simd<i16, 16>;
    pub type i16x32 = Simd<i16, 32>;

    pub type i32x2 = Simd<i32, 2>;
    pub type i32x4 = Simd<i32, 4>;
    pub type i32x8 = Simd<i32, 8>;
    pub type i32x16 = Simd<i32, 16>;

    pub type i64x1 = Simd<i64, 1>;
    pub type i64x2 = Simd<i64, 2>;
    pub type i64x4 = Simd<i64, 4>;
    pub type i64x8 = Simd<i64, 8>;

    pub type u8x16 = Simd<u8, 16>;
    pub type u64x2 = Simd<u8, 16>;
}

pub mod ffi {
    use super::*;

    pub type c_int = crate::cfg_select! {
        target_c_int = "i16" => i16,
        target_c_int = "i32" => i32,
    };

    pub type c_uint = crate::cfg_select! {
        target_c_int = "i16" => u16,
        target_c_int = "i32" => u32,
    };

    #[repr(transparent)]
    #[lang = "va_list"]
    pub struct VaList<'a> {
        inner: VaListInner,
        _marker: PhantomCovariantLifetime<'a>,
    }

    #[rustc_intrinsic]
    const unsafe fn va_arg<T>(ap: &mut VaList<'_>) -> T;

    impl VaList<'_> {
        pub unsafe fn next_arg<T>(&mut self) -> T {
            va_arg(self)
        }
    }

    #[repr(transparent)]
    struct PhantomCovariantLifetime<'a>(PhantomCovariant<&'a ()>);

    #[repr(transparent)]
    struct PhantomCovariant<T>(PhantomData<fn() -> T>);

    cfg_select! {
        all(
            target_arch = "aarch64",
            not(target_vendor = "apple"),
            not(target_os = "uefi"),
            not(windows)
        ) => {
            #[repr(C)]
            struct VaListInner {
                stack: *const c_void,
                gr_top: *const c_void,
                vr_top: *const c_void,
                gr_offs: i32,
                vr_offs: i32,
            }
        }
        all(target_arch = "powerpc", not(target_os = "uefi"), not(windows)) => {
            #[repr(C)]
            #[rustc_pass_indirectly_in_non_rustic_abis]
            struct VaListInner {
                gpr: u8,
                fpr: u8,
                reserved: u16,
                overflow_arg_area: *const c_void,
                reg_save_area: *const c_void,
            }
        }
        target_arch = "s390x" => {
            #[repr(C)]
            #[rustc_pass_indirectly_in_non_rustic_abis]
            struct VaListInner {
                gpr: i64,
                fpr: i64,
                overflow_arg_area: *const c_void,
                reg_save_area: *const c_void,
            }
        }
        all(target_arch = "x86_64", not(target_os = "uefi"), not(windows)) => {
            #[repr(C)]
            #[rustc_pass_indirectly_in_non_rustic_abis]
            struct VaListInner {
                gp_offset: i32,
                fp_offset: i32,
                overflow_arg_area: *const c_void,
                reg_save_area: *const c_void,
            }
        }
        target_arch = "xtensa" => {
            #[repr(C)]
            #[rustc_pass_indirectly_in_non_rustic_abis]
            struct VaListInner {
                stk: *const i32,
                reg: *const i32,
                ndx: i32,
            }
        }

        all(target_arch = "hexagon", target_env = "musl") => {
            #[repr(C)]
            #[rustc_pass_indirectly_in_non_rustic_abis]
            struct VaListInner {
                __current_saved_reg_area_pointer: *const c_void,
                __saved_reg_area_end_pointer: *const c_void,
                __overflow_area_pointer: *const c_void,
            }
        }

        _ => {
            #[repr(transparent)]
            struct VaListInner {
                ptr: *const c_void,
            }
        }
    }
}

#[lang = "panic_info"]
struct PanicInfo<'a> {
    _marker: &'a (),
}

#[lang = "panic_location"]
struct PanicLocation {
    file: &'static str,
    line: u32,
    column: u32,
}

#[panic_handler]
fn panic_handler(_: &PanicInfo<'_>) -> ! {
    loop {}
}

#[track_caller]
#[lang = "panic_misaligned_pointer_dereference"] // needed by codegen for panic on misaligned pointer deref
#[rustc_nounwind] // `CheckAlignment` MIR pass requires this function to never unwind
fn panic_misaligned_pointer_dereference(_required: usize, _found: usize) -> ! {
    loop {}
}

#[track_caller]
#[lang = "panic_null_pointer_dereference"] // needed by codegen for panic on null pointer deref
#[rustc_nounwind] // `CheckNull` MIR pass requires this function to never unwind
fn panic_null_pointer_dereference() -> ! {
    loop {}
}
