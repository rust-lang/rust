// Issue #74706.
struct Foo;
struct Wrapper<T>(T);

fn use_val<T>(_: &mut T) {}

impl Foo {
    fn call_it(&mut self) {
        use_val(&mut Wrapper(self));
        self; //~ ERROR: use of moved value: `self`
    }
    fn call_fr(&mut self) {
        use_val(&mut Wrapper(&mut self)); //~ ERROR: cannot borrow `self` as mutable
        self;
    }
}
fn bar(_: &mut i32) {}
macro_rules! expand {
    ($e:expr) => {
        bar(&mut $e) //~ ERROR: cannot borrow
    };
}
fn foo(x: &mut i32) {
    expand!(x);
}
fn main() {}
