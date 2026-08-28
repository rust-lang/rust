fn main() {
    let __isize = 0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffff_ff;
    //~^ ERROR integer literal is too large
}

//@ reference: expr.literal.int.u128-value
