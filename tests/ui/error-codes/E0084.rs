#[repr(i32)] //~ ERROR: E0084
enum Foo {}

fn main() {
}

//@ reference: layout.repr.primitive.constraint
