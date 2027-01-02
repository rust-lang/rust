#[macro_export]
macro_rules! wrap {
    ($value:expr) => {{
        static VALUE: u32 = $value;
        VALUE
    }};
    (nested, $value:expr) => {{
        static OUTER: u32 = $crate::wrap!($value);
        OUTER
    }};
}
