// ignore-tidy-file-tab

static FOO: u8 = b'\f';  //~ ERROR unknown byte escape

pub fn main() {
    b'\f';  //~ ERROR unknown byte escape
    b'\x0Z';  //~ ERROR invalid character in numeric character escape: `Z`
    b'	';  //~ ERROR byte constant must be escaped
    b''';  //~ ERROR byte constant must be escaped
    b'é';  //~ ERROR non-ASCII character in byte literal
    b'a  //~ ERROR unterminated byte constant [E0763]
}

//@ reference: expr.literal.byte-char.escape
//@ reference: lex.token.byte.intro
//@ reference: lex.token.byte.syntax
//@ reference: lex.token.str-byte.escape
//@ reference: lex.token.str-byte.escape-byte
