pub fn main() {
    let s = "\u{260311111111}"; //~ ERROR overlong unicode escape
}

//@ reference: lex.token.literal.char-escape.unicode
