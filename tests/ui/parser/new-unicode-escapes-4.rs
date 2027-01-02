pub fn main() {
    let s = "\u{lol}";
     //~^ ERROR invalid character in unicode escape: `l`
}

//@ reference: expr.literal.escape.unicode
//@ reference: lex.token.literal.char-escape.unicode
