fn main() {
    let x = r###"here's a long string"# "# "##;
    //~^ ERROR unterminated raw string
}

//@ reference: lex.token.literal.str-raw.body
