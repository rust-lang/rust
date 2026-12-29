struct S;
impl S {
    fn getattr(&self, _: (), attr_name: usize) -> i64 { attr_name as i64 }
}
fn return_object(x: S) -> i64 {
    let size = 1;
    let a = x.getattr(py, attr_name: size);
    //~^ ERROR: named arguments are not supported in Rust
    let _ = getattr(&x, py, attr_name: size);
    //~^ ERROR: named arguments are not supported in Rust
    let _ = getattr(py, attr_name: size);
    //~^ ERROR: invalid `struct` delimiters or `fn` call arguments
    let _ = <() as T>::getattr(&x, py, attr_name: size);
    //~^ ERROR: named arguments are not supported in Rust
    // This can't possibly be a struct:
    let _ = <() as T>::getattr(py, attr_name: size);
    //~^ ERROR: named arguments are not supported in Rust
    a
}

fn main() {
    let _ = return_object(S);
}
