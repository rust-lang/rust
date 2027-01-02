pub fn main() {
    let s = "\u{2603"; //~ ERROR unterminated unicode escape
}

//@ reference: lex.token.literal.char-escape.unicode
