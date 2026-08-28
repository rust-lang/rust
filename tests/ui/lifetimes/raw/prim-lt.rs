//@ check-pass
//@ edition: 2021

// Checks a primitive name can be defined as a lifetime.

fn foo<'r#i32>() {}

fn main() {}

//@ reference: lex.token.life.syntax
