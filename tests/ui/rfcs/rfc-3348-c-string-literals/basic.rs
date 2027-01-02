//@ run-pass
//@ edition: 2021

fn main() {
    assert_eq!(b"test\0", c"test".to_bytes_with_nul());
}

//@ reference: expr.literal.c-string.result
//@ reference: expr.literal.c-string.type
//@ reference: lex.token.str-c.intro
//@ reference: lex.token.str-c.null
