// Check what happens when we forbid a group but
// then allow a member of that group.

#![forbid(unused)]

#[allow(unused_variables)]
//~^ ERROR incompatible with previous forbid
fn main() {
    let a: ();
}
