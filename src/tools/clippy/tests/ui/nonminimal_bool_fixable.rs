#![warn(clippy::nonminimal_bool)]

// #18012: If-let don't allow `||` in this position without brackets
fn negated_bool_in_let_chain() {
    let (a, b) = (true, false);
    let opt: Option<u8> = Some(1);

    if let Some(_) = opt
        && !(a && !b)
    //~^ nonminimal_bool
    {}

    if !(a && !b)
    //~^ nonminimal_bool
        && let Some(_) = opt
    {}
}

fn main() {}
