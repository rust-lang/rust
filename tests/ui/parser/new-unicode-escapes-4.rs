pub fn main() {
    let s = "\u{lol}";
     //~^ ERROR invalid character in unicode escape: `l`
}

//@ reference: lex.token.literal.char-escape.unicode
