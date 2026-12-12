//@ compile-flags: --crate-type=lib

struct Local<T>(T);
struct Plain;

impl<T> PartialOrd<T> for &'static [Local<T>] {
    //~^ ERROR only traits defined in the current crate can be implemented for arbitrary types
    fn partial_cmp(&self, other: &T) -> Option<std::cmp::Ordering> {
        todo!()
    }
}

impl<T> PartialOrd<T> for &'static [Plain] {
    //~^ ERROR only traits defined in the current crate can be implemented for arbitrary types
    fn partial_cmp(&self, other: &T) -> Option<std::cmp::Ordering> {
        todo!()
    }
}
