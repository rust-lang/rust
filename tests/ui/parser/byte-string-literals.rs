static FOO: &'static [u8] = b"\f";  //~ ERROR unknown byte escape

//@ reference: expr.literal.byte-string.escape
//@ reference: lex.token.str-byte-raw.body
//@ reference: lex.token.str-byte.escape
//@ reference: lex.token.str-byte.escape-byte
//@ reference: lex.token.str-byte.intro
//@ reference: lex.token.str-byte.syntax
pub fn main() {
    b"\f";  //~ ERROR unknown byte escape
    b"\x0Z";  //~ ERROR invalid character in numeric character escape: `Z`
    b"é";  //~ ERROR non-ASCII character in byte string literal
    br##"é"##;  //~ ERROR non-ASCII character in raw byte string literal
    b"a  //~ ERROR unterminated double quote byte string
}
