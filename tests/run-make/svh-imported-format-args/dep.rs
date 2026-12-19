#[macro_export]
macro_rules! panic_with_value {
    ($x:expr) => {
        panic!("x = {}", $x)
    };
}

#[macro_export]
macro_rules! format_with_capture {
    ($x:expr) => {{
        let value = $x;
        let width = 8usize;
        let precision = 2usize;
        format!("{value:width$.precision$} {value:?}")
    }};
}
