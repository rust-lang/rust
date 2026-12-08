// This is not autofixable because we give extra suggestions to end the first expression with `;`.
fn foo(a: Option<u32>, b: Option<u32>) -> bool {
    if let Some(x) = a { true } else { false }
    //~^ ERROR mismatched types
    //~| ERROR mismatched types
    && //~ ERROR mismatched types
    if let Some(y) = a { true } else { false }
}

fn bar() -> bool {
    false
}

fn main() {
    if true { true } else { false } && true;
    //~^ ERROR mismatched types
    //~| ERROR mismatched types
    if true { true } else { false } && if true { true } else { false };
    //~^ ERROR mismatched types
    //~| ERROR mismatched types
    if true { true } else { false } if true { true } else { false };
    //~^ ERROR mismatched types
    //~| ERROR mismatched types
    if true { bar() } else { bar() } && if true { bar() } else { bar() };
    //~^ ERROR mismatched types
    //~| ERROR mismatched types
    if true { bar() } else { bar() } if true { bar() } else { bar() };
    //~^ ERROR mismatched types
    //~| ERROR mismatched types
    let _ = if true { true } else { false } && true; // ok
}

mod assign_op {
    fn foo() -> i32 {
        {2} += {2} //~ ERROR expected expression, found `+=`
        //~^ ERROR mismatched types
        //~| ERROR invalid left-hand side of assignment
    }

    fn bar() -> i32 {
        {2} += 2 //~ ERROR expected expression, found `+=`
        //~^ ERROR mismatched types
        //~| ERROR invalid left-hand side of assignment
    }

    fn zul() -> u32 {
        let foo = 3;
        { 42 } += foo; //~ ERROR expected expression, found `+=`
        //~| ERROR invalid left-hand side of assignment
        32
    }

    fn baz() -> i32 {
        { 3 } *= 3 //~ ERROR expected expression, found `*=`
        //~^ ERROR mismatched types
        //~| ERROR invalid left-hand side of assignment
    }

    fn moo(x: u32) -> bool {
        match x {
            _ => 1,
        } >= 0 //~ ERROR expected expression
    }

    fn qux() -> u32 {
        {2} -= 2 //~ ERROR expected expression, found `-=`
        //~^ ERROR mismatched types
        //~| ERROR invalid left-hand side of assignment
    }

    fn space_cadet() -> bool {
        { true } |= { true }
        //~^ ERROR expected expression
        //~| ERROR mismatched types
        //~| ERROR invalid left-hand side of assignment
    }

    fn revenge_from_mars() -> bool {
        { true } &= { true } //~ ERROR expected expression
        //~^ ERROR mismatched types
        //~| ERROR invalid left-hand side of assignment
    }

    // This gets corrected by adding a semicolon, instead of parens.
    // It's placed here to help keep track of the way this diagnostic
    // needs to interact with type checking to avoid MachineApplicable
    // suggestions that actually break stuff.
    //
    // If you're wondering what happens if that `foo()` is a `true` like
    // all the ones above use? Nothing. It makes neither suggestion in
    // that case.
    fn asteroids() -> impl FnOnce() -> bool { //~ ERROR expected `FnOnce()` signature, found `()`
        { foo() } |= { true } //~ ERROR no implementation for `i32 |= bool`
        //~^ ERROR expected expression, found `|=`
        //~| ERROR invalid left-hand side of assignment
    }

    // https://github.com/rust-lang/rust/issues/105179
    fn r#match() -> i32 {
        match () { () => 1 } += match () { () => 1 } //~ ERROR expected expression, found `+=`
        //~^ ERROR mismatched types
        //~| ERROR invalid left-hand side of assignment
    }

    // https://github.com/rust-lang/rust/issues/102171
    fn r#unsafe() -> i32 {
        unsafe { 1 } += unsafe { 1 } //~ ERROR expected expression, found `+=`
        //~| ERROR invalid left-hand side of assignment
        //~| ERROR mismatched types
    }

    fn matches() -> bool {
        match () { _ => true } &= match () { _ => true };
        //~^ ERROR invalid left-hand side of assignment
        //~| ERROR expected expression, found `&=`
        match () { _ => true } &= match () { _ => true }
        //~^ ERROR expected `;`, found keyword `match`
        //~| ERROR expected expression, found `&=`
        match () { _ => true } &= true;
        //~^ ERROR expected expression, found `&=`
        //~| ERROR invalid left-hand side of assignment
        match () { _ => true } &= true //~ ERROR mismatched types
        //~| ERROR expected expression, found `&=`
        //~| ERROR invalid left-hand side of assignment
    }
}
