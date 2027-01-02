fn main() {
    println!("{}", 1 <=> 2);
    //~^ERROR invalid comparison operator `<=>`
}

//@ reference: expr.cmp.syntax
