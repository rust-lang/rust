pub fn main() {
    let s = "\u{2603"; //~ ERROR unterminated unicode escape
}

//@ reference: expr.literal.escape.unicode
//@ reference: lex.token.literal.char-escape.unicode
