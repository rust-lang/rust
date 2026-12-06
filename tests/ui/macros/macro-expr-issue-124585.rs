macro_rules! foo {
    () => {};
    //~^ HELP return an expression from the macro expansion
}

macro_rules! bar {
    () => ();
    //~^ HELP return an expression from the macro expansion
}

fn main() {
    let _ = foo![];
    //~^ ERROR macro expansion ends with an incomplete expression: expected expression

    { bar!() };
    //~^ ERROR macro expansion ends with an incomplete expression: expected expression
}
