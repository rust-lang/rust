//@ run-pass
#![feature(const_trait_impl, const_iter, const_closures, const_cmp)]

use std::num::NonZero;
use std::ops::ControlFlow;
use std::range;

const _: () = {
    // ops::Range
    let mut sum = 0;
    for i in 0..5 {
        sum += i;
    }
    assert!(sum == 10);

    // Empty ops::Range
    let mut empty_count = 0;
    for _ in 5..5 {
        empty_count += 1;
    }
    for _ in 10..5 {
        empty_count += 1;
    }
    assert!(empty_count == 0);

    // ops::RangeInclusive (including MAX boundary)
    let mut sum_incl = 0;
    for i in 0..=5 {
        sum_incl += i;
    }
    assert!(sum_incl == 15);

    let mut max_hits = 0;
    for x in 254u8..=255u8 {
        max_hits += 1;
        assert!(x >= 254);
    }
    assert!(max_hits == 2);

    // Empty ops::RangeInclusive
    let mut empty_incl = 0;
    for _ in 5..=4 {
        empty_incl += 1;
    }
    assert!(empty_incl == 0);

    // ops::RangeFrom
    let mut sum_from = 0;
    for i in 3.. {
        if i == 7 {
            break;
        }
        sum_from += i;
    }
    assert!(sum_from == 3 + 4 + 5 + 6);

    // char and NonZero ranges
    let mut chars = 0;
    for _ in 'a'..='z' {
        chars += 1;
    }
    assert!(chars == 26);

    let nz_start = NonZero::new(2u8).unwrap();
    let nz_end = NonZero::new(5u8).unwrap();
    let mut nz_sum = 0u8;
    for x in nz_start..nz_end {
        nz_sum += x.get();
    }
    assert!(nz_sum == 2 + 3 + 4);

    // core::range::{Range, RangeInclusive, RangeFrom}
    let mut new_range_sum = 0;
    for i in (range::Range { start: 1, end: 5 }) {
        new_range_sum += i;
    }
    assert!(new_range_sum == 10);

    let mut new_incl_sum = 0;
    for i in (range::RangeInclusive { start: 1, last: 5 }) {
        new_incl_sum += i;
    }
    assert!(new_incl_sum == 15);

    let mut new_from_sum = 0;
    for i in (range::RangeFrom { start: 10 }) {
        if i == 13 {
            break;
        }
        new_from_sum += i;
    }
    assert!(new_from_sum == 10 + 11 + 12);

    // DoubleEndedIterator & other const Iterator methods
    let mut r = 1..4;
    assert!(r.size_hint() == (3, Some(3)));
    assert!(matches!(r.next_back(), Some(3)));
    assert!(matches!(r.next(), Some(1)));
    assert!(matches!(r.next_back(), Some(2)));
    assert!(matches!(r.next(), None));

    assert!((0..5).count() == 5);
    assert!(matches!((0..5).last(), Some(4)));
    assert!(matches!((0..5).min(), Some(0)));
    assert!(matches!((0..5).max(), Some(4)));
    assert!((0..5).is_sorted());

    assert!((0..=5).count() == 6);
    assert!(matches!((0..=5).last(), Some(5)));
    assert!(matches!((0..=5).min(), Some(0)));
    assert!(matches!((0..=5).max(), Some(5)));
    assert!((0..=5).is_sorted());

    let folded = (1..=4).fold(0, const |acc, x| acc + x);
    assert!(folded == 10);
    let rfolded = (1..=4).rfold(0, const |acc, x| acc * 10 + x);
    assert!(rfolded == 4321);
    let try_folded = (1..=10).try_fold(0, const |acc, x| {
        if x == 5 { ControlFlow::Break(acc) } else { ControlFlow::Continue(acc + x) }
    });
    assert!(matches!(try_folded, ControlFlow::Break(10)));

    assert!((range::Range { start: 0, end: 5 }).into_iter().count() == 5);
    assert!(matches!((range::Range { start: 0, end: 5 }).into_iter().min(), Some(0)));
    assert!(matches!((range::Range { start: 0, end: 5 }).into_iter().max(), Some(4)));
    assert!((range::RangeInclusive { start: 0, last: 5 }).into_iter().count() == 6);
    assert!(matches!((range::RangeInclusive { start: 0, last: 5 }).into_iter().min(), Some(0)));
    assert!(matches!((range::RangeInclusive { start: 0, last: 5 }).into_iter().max(), Some(5)));
};

fn main() {}
