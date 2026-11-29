use std::mem::{ManuallyDrop, transmute};
const DATA: ManuallyDrop<&i32> = unsafe { transmute(4_usize) };

fn main() {
    if let DATA = DATA {} //~ERROR: cannot be used as pattern

    {
        struct W<T, U>(T, U);
        const DATA: ManuallyDrop<&W<i32, W<i32, i32>>> = unsafe { transmute(4_usize) };

        if let DATA = DATA {} //~ERROR: cannot be used as pattern
    }

    {
        // Same struct, but reached through an array element.
        struct W<T, U>(T, U);
        const DATA: ManuallyDrop<&[W<i32, W<i32, i32>>; 2]> = unsafe { transmute(4_usize) };

        if let DATA = DATA {} //~ERROR: cannot be used as pattern
    }

    {
        // Element 0 is in-bounds, while projecting to element 1 goes out of bounds.
        #[derive(PartialEq, Eq)]
        #[repr(u8)]
        enum E {
            A = 0,
            B([u8; 16]),
        }
        const X: u8 = 0;
        const DATA: ManuallyDrop<&[E; 2]> = unsafe { transmute(&X) };

        if let DATA = DATA {} //~ERROR: cannot be used as pattern
    }

    {
        // Reading pointer provenance as an integer behind `ManuallyDrop`.
        const PTR: &u8 = &0;
        const DATA: ManuallyDrop<&usize> = unsafe { transmute(&PTR) };

        if let DATA = DATA {} //~ERROR: cannot be used as pattern
    }
}
