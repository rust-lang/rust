// Demonstrate cases where we currently fail to detect likely unparenthesized struct literals in
// conditions (which are Expression_NoStructExpressions). It's hard to heuristically detect them
// w/o accidentally regressing valid code (CC <https://github.com/rust-lang/rust/issues/168387>).
//
// Tracked in <https://github.com/rust-lang/rust/issues/147877>.

fn consume(_: u32) {}

fn main() {
    condition();
    call_argument();
    while_expression();
}

fn condition() {
    let foo = Foo { x: 3 };
    let x = 3;
    let _ = if foo == Foo { x } { x } else { 0 }; //~ ERROR expected one of
}

fn call_argument() {
    let foo = Foo { x: 3 };
    let x = 3;
    consume(if &foo == &Foo { x } { x } else { 0 });
    //~^ ERROR expected one of
    //~| ERROR expected one of
}

fn while_expression() {
    let foo = Foo { x: 3 };
    let x = 3;
    let _ = while foo == Foo { x } {}; //~ ERROR expected one of
}

#[derive(Eq, PartialEq)]
struct Foo {
    x: u32,
}
