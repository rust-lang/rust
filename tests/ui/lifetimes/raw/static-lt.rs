//@ check-pass
//@ edition: 2021

// Makes sure that `'r#static` is `'static`

const FOO: &'r#static str = "hello, world";

fn main() {}

//@ reference: lex.token.life.raw.allowed
//@ reference: lex.token.life.raw.intro
