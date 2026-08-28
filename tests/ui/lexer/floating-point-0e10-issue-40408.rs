//@ run-pass
fn main() {
    println!("{}", 0E+10);
    println!("{}", 0e+10);
    println!("{}", 00e+10);
    println!("{}", 00E+10);
}

//@ reference: lex.token.literal.float.form
//@ reference: lex.token.literal.float.syntax
