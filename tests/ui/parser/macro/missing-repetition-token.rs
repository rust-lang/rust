macro_rules! checked_sum {
    ( $first:expr $(, $rest:expr ) $(,)? ) => {
        //~^ ERROR: expected one of: `*`, `+`, or `?`
        //~| ERROR: `$first:expr` may be followed by `?`, which is not allowed for `expr` fragments
        //~| ERROR: `$rest:expr` is followed by `?`, which is not allowed for `expr` fragments
        [$($rest),*].into_iter().try_fold($first, |a, b| a.checked_add(*b))
    }
}

fn main() {
    assert_eq!(checked_sum!(1_isize), Some(1));
    assert_eq!(checked_sum!(1_usize, 2, 3), Some(6));
    assert_eq!(checked_sum!(40_i8, 50, 60), None);
    assert_eq!(checked_sum!(40_u8, 50, 60), Some(150));
}
