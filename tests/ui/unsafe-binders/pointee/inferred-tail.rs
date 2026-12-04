//@ revisions: resolved ambiguous
//@[resolved] check-pass
//@ compile-flags: -Znext-solver

#![feature(ptr_metadata, unsafe_binders)]
#![allow(incomplete_features)]

use std::mem::ManuallyDrop;
use std::ptr::Pointee;

fn length<T: ?Sized>() -> Option<*const T>
where
    unsafe<> ManuallyDrop<T>: Pointee<Metadata = usize>,
{
    None
}

fn main() {
    let pointee = length(); //[ambiguous]~ ERROR type annotations needed
    #[cfg(resolved)]
    let _: Option<*const [u8]> = pointee;
}
