static s: &'static str =
    r#" string literal goes on
        and on
    //~^^ ERROR unterminated raw string

//@ reference: lex.token.literal.str-raw.body
