//@ run-rustfix

pub fn foo<T>(s: &[T], t: &[T]) {
    let _ = s == t; //~ ERROR: cannot compare `&[T]`
}

fn main() {}
