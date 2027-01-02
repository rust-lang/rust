// Detect the weird lifetime below:
fn foo<'a>(
    _: &'a mut &'a str,
    //~^ HELP: `&'a mut &'a str` shares a lifetime between an inner and an outer reference
    //~| NOTE: consider changing the lifetimes of this type
) {
}

fn main() {
    let mut x = "test";
    foo(&mut x); //~ NOTE: mutable borrow occurs here
    assert_eq!(x, "test");
    //~^ ERROR: cannot borrow `x`
}
