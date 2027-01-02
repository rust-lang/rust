//@check-pass

mod x {
    #[rustfmt::skip]
    #[macro_export]
    macro_rules!_a {
        () => { "Hello world" };
    }
}

pub use crate::_a as a;

fn main(){}
