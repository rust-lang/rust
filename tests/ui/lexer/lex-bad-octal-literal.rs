fn main() {
    0o18; //~ ERROR invalid digit for a base 8 literal
    0o1234_9_5670;  //~ ERROR invalid digit for a base 8 literal
}

//@ reference: lex.token.literal.int.kind-oct
//@ reference: lex.token.literal.int.out-of-range
