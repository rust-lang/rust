#![feature(min_specialization)]

pub trait Value: Sized { fn value(self) -> u8; }
// Base (specialized downstream)
impl<T> Value for T { default fn value(self) -> u8 { 1 } }
