//@ run-pass
//@ edition: 2021

fn main() {
    assert_eq!(
        c"\xEF\x80🦀\u{1F980}".to_bytes_with_nul(),
        &[0xEF, 0x80, 0xF0, 0x9F, 0xA6, 0x80, 0xF0, 0x9F, 0xA6, 0x80, 0x00],
    );
}

//@ reference: expr.literal.c-string.escape
//@ reference: expr.literal.c-string.result
//@ reference: expr.literal.escape.hex-octet
//@ reference: lex.token.str-c.char-unicode
//@ reference: lex.token.str-c.escape-byte
//@ reference: lex.token.str-c.escape-unicode
