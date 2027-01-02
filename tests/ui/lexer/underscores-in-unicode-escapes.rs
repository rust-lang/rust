//! Regression test for https://github.com/rust-lang/rust/issues/43692
//@ run-pass
fn main() {
    assert_eq!('\u{10__FFFF}', '\u{10FFFF}');
    assert_eq!("\u{10_F0FF__}foo\u{1_0_0_0__}", "\u{10F0FF}foo\u{1000}");
}

//@ reference: expr.literal.char.result
//@ reference: expr.literal.escape.unicode
//@ reference: lex.token.literal.char-escape.unicode
//@ reference: lex.token.literal.char.syntax
