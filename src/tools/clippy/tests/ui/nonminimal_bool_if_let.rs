#![warn(clippy::nonminimal_bool)]

fn issue18012() {
    let (a, b) = (true, true);
    let opt: Option<u8> = Some(1);

    if let Some(opt) = opt
        && !(a && !b)
    //~^ nonminimal_bool
    {}

    if !(a && !b)
    //~^ nonminimal_bool
        && let Some(opt) = opt
    {}
}

fn main() {}
