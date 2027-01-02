#[cfg(target_arch = "x86")]
use core::arch::x86::x87_f80;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::x87_f80;

#[test]
fn impls() {
    const NEGATIVE_ZERO: x87_f80 =
        x87_f80::from_le_bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80]);

    assert_eq!(x87_f80::default(), NEGATIVE_ZERO);

    const ONE: x87_f80 =
        x87_f80::from_le_bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xff, 0x3f]);
    const NEGATIVE_ONE: x87_f80 =
        x87_f80::from_le_bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0xff, 0xbf]);
    const TWO: x87_f80 =
        x87_f80::from_le_bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x40]);

    assert_eq!(ONE, ONE);
    assert_ne!(ONE, TWO);

    assert!(ONE <= ONE);
    assert!(ONE < TWO);
    assert!(TWO > ONE);
    assert!(TWO >= TWO);

    assert!(NEGATIVE_ONE <= NEGATIVE_ONE);
    assert!(NEGATIVE_ONE < ONE);
    assert!(ONE > NEGATIVE_ONE);
    assert!(ONE >= ONE);

    assert!(ONE < x87_f80::INFINITY);
    assert!(ONE > x87_f80::NEG_INFINITY);

    assert!(x87_f80::MAX < x87_f80::INFINITY);
    assert!(x87_f80::MIN > x87_f80::NEG_INFINITY);

    assert_ne!(ONE, x87_f80::NAN);
    assert_ne!(x87_f80::NAN, x87_f80::NAN);

    assert_eq!(ONE.partial_cmp(&x87_f80::NAN), None);
    assert_eq!(x87_f80::NAN.partial_cmp(&ONE), None);

    assert_eq!(x87_f80::default().to_le_bytes(), [0u8; 10]);

    // The value of `__LDBL_DENORM_MIN__`.
    const SMALLEST_SUBNORMAL: x87_f80 =
        x87_f80::from_le_bytes([0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    assert_eq!(SMALLEST_SUBNORMAL, SMALLEST_SUBNORMAL);

    // The value of `__LDBL_MIN__` but with an exponent of 0. The integer bit is still set,
    // and the disagreement between the integer bit and the exponent makes this value a
    // pseudo-denormal.
    const PSEUDO_DENORMAL: x87_f80 =
        x87_f80::from_le_bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00]);
    assert_eq!(PSEUDO_DENORMAL, PSEUDO_DENORMAL);
    assert_eq!(PSEUDO_DENORMAL, x87_f80::MIN_POSITIVE);
    assert!(SMALLEST_SUBNORMAL < PSEUDO_DENORMAL);

    // `x87_f80::INFINITY` but with the integer bit unset. This value is classified as a NaN.
    const PSEUDO_INFINITY: x87_f80 =
        x87_f80::from_le_bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x7f]);
    assert_ne!(PSEUDO_INFINITY, PSEUDO_INFINITY);
    assert_ne!(PSEUDO_INFINITY, x87_f80::INFINITY);

    // `x87_f80::NAN` but with the integer bit unset.
    const PSEUDO_NAN: x87_f80 =
        x87_f80::from_le_bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0xff, 0x7f]);
    assert_ne!(PSEUDO_NAN, PSEUDO_NAN);

    // Like `ONE` but with the integer bit unset.
    const UNNORMAL: x87_f80 =
        x87_f80::from_le_bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0xff, 0x3f]);
    assert_ne!(UNNORMAL, UNNORMAL);
}
