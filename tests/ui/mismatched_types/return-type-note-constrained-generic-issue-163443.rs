use std::mem::MaybeUninit;

fn test(x: &mut MaybeUninit<u32>) {
    x.write(1i32); //~ ERROR mismatched types
}
fn join_test() {
    let roles = vec!["editor", "viewer"];
    println!("{}", roles.join(',')); //~ ERROR mismatched types
}

fn main() {}
