//@ reference: macro.decl.scope.macro_use.syntax
#[macro_use(foo, bar)] //~ ERROR `macro_use` on modules does not accept any arguments
mod foo {
}

fn main() {
}
