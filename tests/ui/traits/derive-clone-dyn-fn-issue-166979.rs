#[derive(Clone)]
struct Foo {
    bar: Box<dyn Fn()>,
    //~^ERROR the trait bound `dyn Fn(): Clone` is not satisfied
}

fn main() {}
