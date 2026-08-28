// ignore-tidy-file-cr

pub fn main() {
    br"a"; //~ ERROR bare CR not allowed in raw string
    br"é";  //~ ERROR non-ASCII character in raw byte string literal
    br##~"a"~##;  //~ ERROR only `#` is allowed in raw string delimitation
}

//@ reference: lex.token.str-byte-raw.body
//@ reference: lex.token.str-byte-raw.intro
//@ reference: lex.token.str-byte-raw.syntax
