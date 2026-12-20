//! This module contains an unstable quicksort.

use crate::intrinsics;
use crate::slice::sort::shared::pivot::choose_pivot;
use crate::slice::sort::shared::smallsort::UnstableSmallSortTypeImpl;
use crate::slice::sort::unstable::partition::partition_with_sorted_prefix;

/// Kept out of line, so that its stack scratch space isn't part of every recursive quicksort
/// frame.
#[inline(never)]
fn small_sort<T, F>(v: &mut [T], is_less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    T::small_sort(v, is_less);
}

/// Sorts `v` recursively.
///
/// If the slice had a predecessor in the original array, it is specified as `ancestor_pivot`.
///
/// `limit` is the number of allowed imbalanced partitions before switching to pivots from a sorted
/// prefix. If zero, this function will immediately switch.
///
/// `v[..sorted_len]` must be sorted.
pub(crate) fn quicksort<'a, T, F>(
    mut v: &'a mut [T],
    mut ancestor_pivot: Option<&'a T>,
    mut limit: u32,
    mut sorted_len: usize,
    is_less: &mut F,
) where
    F: FnMut(&T, &T) -> bool,
{
    loop {
        if v.len() <= T::small_sort_threshold() {
            small_sort(v, is_less);
            return;
        }

        if limit == 0 {
            // If too many bad pivot choices were made, switch to pivoting on the median of a sorted
            // prefix to guarantee an O(n log n) worst-case, where any k elements are compared with
            // each other at most O(k log n) times.
            crate::hint::cold_path();
            let min_sorted_len = v.len() / 8;
            extend_sorted_prefix(v, sorted_len, min_sorted_len, is_less);
            sorted_len = sorted_len.max(min_sorted_len);
        } else {
            limit -= 1;

            // Choose a pivot and try guessing whether the slice is already sorted.
            let pivot_pos = choose_pivot(v, is_less);

            // Place the pivot at the beginning of the slice, as a sorted prefix of one element.
            v.swap(0, pivot_pos);
            sorted_len = 1;

            // If the chosen pivot is equal to the predecessor, then it's the smallest element in
            // the slice. Partition the slice into elements equal to and elements greater than the
            // pivot. This case is usually hit when the slice contains many duplicate elements.
            if let Some(p) = ancestor_pivot {
                if !is_less(p, &v[0]) {
                    let num_lt = partition_with_sorted_prefix(v, 1, &mut |a, b| !is_less(b, a));

                    // Continue sorting elements greater than the pivot. We know that `num_lt`
                    // contains the pivot. So we can continue after `num_lt`.
                    v = &mut v[(num_lt + 1)..];
                    ancestor_pivot = None;
                    continue;
                }
            }
        }

        // Partition the slice.
        let num_lt = partition_with_sorted_prefix(v, sorted_len, is_less);
        // SAFETY: partition ensures that `num_lt` will be in-bounds.
        unsafe { intrinsics::assume(num_lt < v.len()) };

        // Split the slice into `left`, `pivot`, and `right`.
        let (left, right) = v.split_at_mut(num_lt);
        let (pivot, right) = right.split_at_mut(1);
        let pivot = &pivot[0];

        // Recurse, testing shows no real benefit for recursing into the shorter side.
        quicksort(left, ancestor_pivot, limit, sorted_len / 2, is_less);

        // Continue with the right side.
        v = right;
        ancestor_pivot = Some(pivot);
        sorted_len = (sorted_len - 1) / 2;
    }
}

/// Extends the sorted prefix `v[..sorted_len]` to at least `v[..new_len]`, using elements from
/// `v[new_len..]`. Aborts if `v[new_len..]` is too short, which can't happen if
/// `v.len() >= 2 * new_len`.
#[optimize(size)]
fn extend_sorted_prefix<T, F>(v: &mut [T], mut sorted_len: usize, new_len: usize, is_less: &mut F)
where
    F: FnMut(&T, &T) -> bool,
{
    // A single element is always sorted.
    sorted_len = sorted_len.max(1);

    while sorted_len < new_len {
        // Double prefix size at each step except the last for an O(n log n) mergesort.
        let block_len = sorted_len.min(new_len - sorted_len);
        if new_len + block_len > v.len() {
            intrinsics::abort_immediate();
        }

        // Recursively sort a block at the start of `v[new_len..]`.
        extend_sorted_prefix(&mut v[new_len..], 1, block_len, is_less);

        // Merge the prefix and the new block from back to front.
        let mut left = sorted_len;
        let mut right = new_len + block_len;
        let mut out = sorted_len + block_len;
        while right > new_len {
            // SAFETY: each iteration starts with `left < out < right`, and
            // `right <= new_len + block_len <= v.len()`, as checked above.
            unsafe {
                out -= 1;
                if left > 0 && is_less(v.get_unchecked(right - 1), v.get_unchecked(left - 1)) {
                    left -= 1;
                    v.swap_unchecked(out, left);
                } else {
                    right -= 1;
                    v.swap_unchecked(out, right);
                }
            }
        }
        sorted_len += block_len;
    }
}
