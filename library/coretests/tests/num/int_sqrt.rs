macro_rules! tests {
    ($isqrt_consistency_check_fn_macro:ident : $($T:ident)+) => {
        $(
            mod $T {
                $isqrt_consistency_check_fn_macro!($T);

                // Check that the following produce the correct values from
                // `isqrt`:
                //
                // * the first and last 128 nonnegative values
                // * powers of two, minus one
                // * powers of two
                //
                // For signed types, check that `checked_isqrt` and `isqrt`
                // either produce the same numeric value or respectively
                // produce `None` and a panic. Make sure to do a consistency
                // check for `<$T>::MIN` as well, as no nonnegative values
                // negate to it.
                //
                // For unsigned types check that `isqrt` produces the same
                // numeric value for `$T` and `NonZero<$T>`.
                #[test]
                fn isqrt() {
                    isqrt_consistency_check(<$T>::MIN);

                    let exhaustive_cap = if cfg!(miri) { 31 } else { 127 };
                    for n in (0..=exhaustive_cap)
                        .chain(<$T>::MAX - exhaustive_cap..=<$T>::MAX)
                        .chain((0..<$T>::MAX.count_ones()).map(|exponent| (1 << exponent) - 1))
                        .chain((0..<$T>::MAX.count_ones()).map(|exponent| 1 << exponent))
                    {
                        isqrt_consistency_check(n);

                        let isqrt_n = n.isqrt();
                        assert!(
                            isqrt_n
                                .checked_mul(isqrt_n)
                                .map(|isqrt_n_squared| isqrt_n_squared <= n)
                                .unwrap_or(false),
                            "`{n}.isqrt()` should be lower than {isqrt_n}."
                        );
                        assert!(
                            (isqrt_n + 1)
                                .checked_mul(isqrt_n + 1)
                                .map(|isqrt_n_plus_1_squared| n < isqrt_n_plus_1_squared)
                                .unwrap_or(true),
                            "`{n}.isqrt()` should be higher than {isqrt_n})."
                        );
                    }
                }

                // Check the square roots of:
                //
                // * the first 1,024 perfect squares
                // * halfway between each of the first 1,024 perfect squares
                //   and the next perfect square
                // * the next perfect square after the each of the first 1,024
                //   perfect squares, minus one
                // * the last 1,024 perfect squares
                // * the last 1,024 perfect squares, minus one
                // * halfway between each of the last 1,024 perfect squares
                //   and the previous perfect square
                #[test]
                // Skip this test on Miri, as it takes too long to run.
                #[cfg(not(miri))]
                fn isqrt_extended() {
                    // The correct value is worked out by using the fact that
                    // the nth nonzero perfect square is the sum of the first n
                    // odd numbers:
                    //
                    //  1 = 1
                    //  4 = 1 + 3
                    //  9 = 1 + 3 + 5
                    // 16 = 1 + 3 + 5 + 7
                    //
                    // Note also that the last odd number added in is two times
                    // the square root of the previous perfect square, plus
                    // one:
                    //
                    // 1 = 2*0 + 1
                    // 3 = 2*1 + 1
                    // 5 = 2*2 + 1
                    // 7 = 2*3 + 1
                    //
                    // That means we can add the square root of this perfect
                    // square once to get about halfway to the next perfect
                    // square, then we can add the square root of this perfect
                    // square again to get to the next perfect square, minus
                    // one, then we can add one to get to the next perfect
                    // square.
                    //
                    // This allows us to, for each of the first 1,024 perfect
                    // squares, test that the square roots of the following are
                    // all correct and equal to each other:
                    //
                    // * the current perfect square
                    // * about halfway to the next perfect square
                    // * the next perfect square, minus one
                    let mut n: $T = 0;
                    for sqrt_n in 0..1_024.min((1_u128 << (<$T>::MAX.count_ones()/2)) - 1) as $T {
                        isqrt_consistency_check(n);
                        assert_eq!(
                            n.isqrt(),
                            sqrt_n,
                            "`{sqrt_n}.pow(2).isqrt()` should be {sqrt_n}."
                        );

                        n += sqrt_n;
                        isqrt_consistency_check(n);
                        assert_eq!(
                            n.isqrt(),
                            sqrt_n,
                            "{n} is about halfway between `{sqrt_n}.pow(2)` and `{}.pow(2)`, so `{n}.isqrt()` should be {sqrt_n}.",
                            sqrt_n + 1
                        );

                        n += sqrt_n;
                        isqrt_consistency_check(n);
                        assert_eq!(
                            n.isqrt(),
                            sqrt_n,
                            "`({}.pow(2) - 1).isqrt()` should be {sqrt_n}.",
                            sqrt_n + 1
                        );

                        n += 1;
                    }

                    // Similarly, for each of the last 1,024 perfect squares,
                    // check:
                    //
                    // * the current perfect square
                    // * the current perfect square, minus one
                    // * about halfway to the previous perfect square
                    //
                    // `MAX`'s `isqrt` return value is verified in the `isqrt`
                    // test function above.
                    let maximum_sqrt = <$T>::MAX.isqrt();
                    let mut n = maximum_sqrt * maximum_sqrt;

                    for sqrt_n in (maximum_sqrt - 1_024.min((1_u128 << (<$T>::MAX.count_ones()/2)) - 1) as $T..maximum_sqrt).rev() {
                        isqrt_consistency_check(n);
                        assert_eq!(
                            n.isqrt(),
                            sqrt_n + 1,
                            "`{0}.pow(2).isqrt()` should be {0}.",
                            sqrt_n + 1
                        );

                        n -= 1;
                        isqrt_consistency_check(n);
                        assert_eq!(
                            n.isqrt(),
                            sqrt_n,
                            "`({}.pow(2) - 1).isqrt()` should be {sqrt_n}.",
                            sqrt_n + 1
                        );

                        n -= sqrt_n;
                        isqrt_consistency_check(n);
                        assert_eq!(
                            n.isqrt(),
                            sqrt_n,
                            "{n} is about halfway between `{sqrt_n}.pow(2)` and `{}.pow(2)`, so `{n}.isqrt()` should be {sqrt_n}.",
                            sqrt_n + 1
                        );

                        n -= sqrt_n;
                    }
                }

                // Check edge cases of the inverse newton implementation for u64 and u128:
                // * k^2 - 1, k^2 and (k + 1)^2 - 1 for k near 2^16, 2^24, ..., 2^56
                // * the boundaries of the seed table, for each input width
                // * 4^j - 1, 4^j and 4^j + 1
                // * values just above `u32::MAX` and `u64::MAX`
                #[test]
                // Skip this test on Miri, as it takes too long to run.
                #[cfg(not(miri))]
                fn isqrt_edge_cases() {
                    let near_squares = [16, 24, 32, 40, 48, 56].into_iter().flat_map(
                        |bits| { let base = 1_u128 << bits;
                        (base - 2..=base + 2).flat_map(|k| [k * k - 1, k * k, (k + 1) * (k + 1) - 1])
                    });
                    let table_boundaries = [16, 32, 64, 128].into_iter().flat_map(|width| {
                        (width - 10..=width - 9).flat_map(|shift| {
                            (128_u128..512).flat_map(move |k| {
                                let boundary = k << shift;
                                [boundary - 1, boundary, boundary + 1]
                            })
                        })
                    });
                    let powers_of_four = (0..64).flat_map(|j| {
                        let power = 1_u128 << (2 * j);
                        [power - 1, power, power + 1]
                    });
                    let above_max = [u32::MAX as u128, u64::MAX as u128]
                        .into_iter()
                        .flat_map(|max| max + 1..=max + 128);

                    let candidates =
                        near_squares.chain(table_boundaries).chain(powers_of_four).chain(above_max);

                    // Skip values that don't fit in `$T`.
                    for n in candidates.filter_map(|n| <$T>::try_from(n).ok()) {
                        isqrt_consistency_check(n);

                        let isqrt_n = n.isqrt();
                        assert!(
                            isqrt_n.checked_mul(isqrt_n).is_some_and(|isqrt_n_squared| isqrt_n_squared <= n),
                            "`{n}.isqrt()` should be lower than {isqrt_n}."
                        );
                        assert!(
                            (isqrt_n + 1)
                                .checked_mul(isqrt_n + 1)
                                .is_none_or(|isqrt_n_plus_1_squared| n < isqrt_n_plus_1_squared),
                            "`{n}.isqrt()` should be higher than {isqrt_n}."
                        );
                    }
                }
            }
        )*
    };
}

macro_rules! signed_check {
    ($T:ident) => {
        /// This takes an input and, if it's nonnegative or
        #[doc = concat!("`", stringify!($T), "::MIN`,")]
        /// checks that `isqrt` and `checked_isqrt` produce equivalent results
        /// for that input and for the negative of that input.
        ///
        /// # Note
        ///
        /// This cannot check that negative inputs to `isqrt` cause panics if
        /// panics abort instead of unwind.
        fn isqrt_consistency_check(n: $T) {
            // `<$T>::MIN` will be negative, so ignore it in this nonnegative
            // section.
            if n >= 0 {
                assert_eq!(
                    Some(n.isqrt()),
                    n.checked_isqrt(),
                    "`{n}.checked_isqrt()` should match `Some({n}.isqrt())`.",
                );
            }

            // `wrapping_neg` so that `<$T>::MIN` will negate to itself rather
            // than panicking.
            let negative_n = n.wrapping_neg();

            // Zero negated will still be nonnegative, so ignore it in this
            // negative section.
            if negative_n < 0 {
                assert_eq!(
                    negative_n.checked_isqrt(),
                    None,
                    "`({negative_n}).checked_isqrt()` should be `None`, as {negative_n} is negative.",
                );

                // `catch_unwind` only works when panics unwind rather than abort.
                #[cfg(panic = "unwind")]
                {
                    std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| (-n).isqrt())).expect_err(
                        &format!("`({negative_n}).isqrt()` should have panicked, as {negative_n} is negative.")
                    );
                }
            }
        }
    };
}

macro_rules! unsigned_check {
    ($T:ident) => {
        /// This takes an input and, if it's nonzero, checks that `isqrt`
        /// produces the same numeric value for both
        #[doc = concat!("`", stringify!($T), "` and ")]
        #[doc = concat!("`NonZero<", stringify!($T), ">`.")]
        fn isqrt_consistency_check(n: $T) {
            // Zero cannot be turned into a `NonZero` value, so ignore it in
            // this nonzero section.
            if n > 0 {
                assert_eq!(
                    n.isqrt(),
                    core::num::NonZero::<$T>::new(n)
                        .expect(
                            "Was not able to create a new `NonZero` value from a nonzero number."
                        )
                        .isqrt()
                        .get(),
                    "`{n}.isqrt` should match `NonZero`'s `{n}.isqrt().get()`.",
                );
            }
        }
    };
}

tests!(signed_check: i8 i16 i32 i64 i128);
tests!(unsigned_check: u8 u16 u32 u64 u128);

mod internals {
    use core::num::imp::int_sqrt::{
        TABLE_BITS, TABLE_OFFSET, U64_STEPS, newton_step_u32, rsqrt_q62, rsqrt_seed,
    };

    /// |y * sqrt(a) - 1| for y in Q`y_frac` and a in Q`a_frac`.
    fn rel_err(y: u64, y_frac: i32, a: u64, a_frac: i32) -> f64 {
        let y = y as f64 * 2f64.powi(-y_frac);
        let a = a as f64 * 2f64.powi(-a_frac);
        (y * a.sqrt() - 1.0).abs()
    }

    /// The y < 2 lemma and the u128 row of the precision table: `rsqrt_q62`
    /// at both ends of every seed-table interval, where the seed error peaks.
    #[test]
    fn rsqrt_q62_seed_interval_ends() {
        let shift = 64 - TABLE_BITS;
        let mut worst = 0f64;
        for k in TABLE_OFFSET as u64..1 << TABLE_BITS {
            let lo = k << shift;
            let hi = (((k as u128 + 1) << shift) - 1) as u64;
            for a in [lo, hi] {
                let y = rsqrt_q62(a);
                assert!(y < 2 << 62, "y >= 2 for a = {a:#x}");
                worst = worst.max(rel_err(y, 62, a, 64));
            }
        }
        // Add the truncation of a to get E, as in the precision table.
        let bits = -(worst + 2f64.powi(-62)).log2();
        assert!(bits >= 34.2, "u128 row claims 34.2 bits, got {bits:.3}");
    }

    /// The y < 2 lemma for u32 steps and the u64 row of the precision table:
    /// every a in [2^30, 2^32) in Q32.
    #[test]
    #[ignore = "exhaustive over 3 * 2^30 values; run with --ignored in a release build"]
    fn newton_u32_exhaustive() {
        let mut worst = 0f64;
        for a in 1u32 << 30..=u32::MAX {
            let mut y = rsqrt_seed(a) << (30 - 15);
            for step in 0..U64_STEPS {
                y = newton_step_u32(y, a);
                assert!(y < 2 << 30, "step {step}: y >= 2 for a = {a:#x}");
            }
            worst = worst.max(rel_err(y as u64, 30, a as u64, 32));
        }
        // Add the truncation of a to get E, as in the precision table.
        let bits = -(worst + 2f64.powi(-30)).log2();
        assert!(bits >= 17.4, "u64 row claims 17.4 bits, got {bits:.3}");
    }
}
