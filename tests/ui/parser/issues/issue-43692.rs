fn main() {
    '\u{_10FFFF}'; //~ ERROR invalid start of unicode escape
}

//@ reference: lex.token.literal.char.syntax
