//
// This test needs to the last one appearing in this file as it kills the parser
static c: char =
    '●  //~ ERROR: unterminated character literal
;

//@ reference: lex.token.literal.char.intro
//@ reference: lex.token.literal.char.syntax
