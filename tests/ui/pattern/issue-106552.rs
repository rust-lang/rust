fn main() {
    let 5 = 6;
    //~^ error refutable pattern in local binding [E0005]

    let x @ 5 = 6;
    //~^ error refutable pattern in local binding [E0005]
}

//@ reference: patterns.ident.refutable
//@ reference: patterns.literal.refutable
