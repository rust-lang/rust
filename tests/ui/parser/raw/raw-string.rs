fn main() {
    let x = r##"lol"#;
    //~^ ERROR unterminated raw string
}

//@ reference: lex.token.literal.str-raw.body
