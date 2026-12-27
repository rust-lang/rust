#![feature(specialization)]
#![allow(incomplete_features)]

pub trait Marker {}

pub trait Value {
    fn value() -> u8;
}

impl<T> Value for T {
    default fn value() -> u8 { 1 }
}

impl<T: Marker> Value for T {
    fn value() -> u8 { 2 }
}
