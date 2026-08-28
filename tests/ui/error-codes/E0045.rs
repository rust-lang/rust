extern "Rust" { fn foo(x: u8, ...); }   //~ ERROR E0045

fn main() {
}

//@ reference: items.extern.variadic.conventions
