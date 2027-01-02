fn main() {
    let a = 1_is; //~ ERROR invalid suffix
    let b = 2_us; //~ ERROR invalid suffix
}

//@ reference: lex.token.literal.suffix.parse
