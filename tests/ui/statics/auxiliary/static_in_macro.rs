#[macro_export]
macro_rules! define_static {
    ($value:expr) => {
        static VALUE: u32 = $value;
    };
}
