static s: &'static str =
    r#~"#"~# //~ ERROR found invalid character; only `#` is allowed in raw string delimitation
;

//@ reference: lex.token.literal.str-raw.syntax
