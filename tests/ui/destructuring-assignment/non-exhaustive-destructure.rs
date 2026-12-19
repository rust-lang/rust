fn main() {
    None = Some(3);
    //~^ ERROR refutable pattern in assignment
}

//@ reference: expr.assign.destructure.irrefutable
