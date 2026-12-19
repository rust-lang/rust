#[repr(C)] //~ ERROR: E0084
enum Foo {}

#[repr(u8, align(1))] //~ ERROR: E0084
enum Bar {}

fn main() {}

//@ reference: layout.repr.primitive.constraint
