#[macro_export]
macro_rules! define_fn {
    ($len:expr) => {
        fn inner<T>(_: [T; $len]) {}
    };
}
