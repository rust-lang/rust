//@ run-pass
//@ ignore-backends: gcc
#![feature(
    const_c_variadic,
    c_variadic_va_arg_safe,
    const_destruct,
    f128,
    cfg_c_types,
    c_longdouble
)]
#![cfg_attr(
    any(target_arch = "powerpc", target_arch = "powerpc64"),
    feature(powerpc_ppcf128, stdarch_powerpc)
)]
#![cfg_attr(any(target_arch = "x86", target_arch = "x86_64"), feature(x87_f80))]
#![allow(unused_features)] // c_variadic_int128 is only used on 64-bit targets.

#[cfg(target_arch = "powerpc")]
use std::arch::powerpc::ppcf128;
#[cfg(target_arch = "powerpc64")]
use std::arch::powerpc64::ppcf128;
use std::ffi::*;

// In rustc we implement `va_arg` for the callee reading from a VaList, but still rely on LLVM
// for exactly how to pass c-variadic arguments and for constructing the VaList. Here we test
// that the rustc implementation works with what LLVM gives us.

#[allow(improper_ctypes_definitions)]
const unsafe extern "C" fn variadic<T: VaArgSafe>(mut ap: ...) -> (T, T) {
    let x = ap.next_arg::<T>();
    // Intersperse a small type to test alignment logic. A `u32` (i.e. `c_uint`) is the smallest
    // type that implements `VaArgSafe` (except on some 16-bit targets): smaller types would
    // automatically be promoted.
    assert!(ap.next_arg::<u32>() == 0xAAAA_AAAA);
    let y = ap.next_arg::<T>();

    (x, y)
}

macro_rules! roundtrip {
    ($ty:ty, $a:expr, $b:expr) => {
        const {
            let a: $ty = $a;
            let b: $ty = $b;
            let (x, y) = variadic::<$ty>(a, 0xAAAA_AAAAu32, b);
            assert!(a == x);
            assert!(b == y);
        }

        let a: $ty = $a;
        let b: $ty = $b;
        assert_eq!(variadic::<$ty>(a, 0xAAAA_AAAAu32, b), (a, b))
    };
}

macro_rules! roundtrip_ne_bytes {
    ($ty:ty, $a:expr, $b:expr) => {
        const {
            let a: $ty = $a;
            let b: $ty = $b;
            let (x, y) = variadic::<$ty>(a, 0xAAAA_AAAAu32, b);

            let len = a.to_ne_bytes().len();
            let mut buf = [0u8; 16];

            buf.split_at_mut(len).0.copy_from_slice(&a.to_ne_bytes());
            let ai = u128::from_le_bytes(buf);

            buf.split_at_mut(len).0.copy_from_slice(&b.to_ne_bytes());
            let bi = u128::from_le_bytes(buf);

            buf.split_at_mut(len).0.copy_from_slice(&x.to_ne_bytes());
            let xi = u128::from_le_bytes(buf);

            buf.split_at_mut(len).0.copy_from_slice(&y.to_ne_bytes());
            let yi = u128::from_le_bytes(buf);

            assert!(ai == xi);
            assert!(bi == yi);
        }

        let a: $ty = $a;
        let b: $ty = $b;

        let (x, y) = variadic::<$ty>(a, 0xAAAA_AAAAu32, b);
        assert_eq!((a.to_ne_bytes(), b.to_ne_bytes()), (x.to_ne_bytes(), y.to_ne_bytes()));
    };
}

fn main() {
    unsafe {
        roundtrip!(f64, 3.14, 6.28);
        roundtrip!(c_double, 3.14, 6.28);
        roundtrip_ne_bytes!(c_double, 3.14, 6.28);

        cfg_select! {
            any(
                target_c_longdouble = "f32",
                target_c_longdouble = "f64",
                target_c_longdouble = "f128"
            ) => {
                roundtrip!(c_longdouble, 3.14, 6.28);
            }
            target_c_longdouble = "ppcf128" => {
                const PI: c_longdouble = c_longdouble::from_components(3.14, 0.0);
                const TAU: c_longdouble = c_longdouble::from_components(6.28, 0.0);
                roundtrip_ne_bytes!(c_longdouble, PI, TAU);
            }
            target_c_longdouble = "x87_f80" => {
                const ONE: c_longdouble = c_longdouble::from_ne_bytes([
                    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xff, 0x3f,
                ]);
                const TWO: c_longdouble = c_longdouble::from_ne_bytes([
                    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x40,
                ]);
                roundtrip_ne_bytes!(c_longdouble, ONE, TWO);
            }
        }

        // NOTE: we only implement VaArgSafe for x87_f80 when it is c_longdouble.
        // On PowerPC the __ibm128 type is still defined even if it is not long double.
        cfg_select! {
            any(target_arch = "powerpc", target_arch = "powerpc64") => {{
                const PI: ppcf128 = ppcf128::from_components(3.14, 0.0);
                const TAU: ppcf128 = ppcf128::from_components(6.28, 0.0);
                roundtrip_ne_bytes!(ppcf128, PI, TAU);
            }}
            _ => { /* no custom float types to test for this architecture */ }
        }
    }
}
