//@ edition: 2021

fn test(x: &'r#r#r ()) {}
//~^ ERROR expected one of

fn main() {}

//@ reference: lex.token.life.syntax
