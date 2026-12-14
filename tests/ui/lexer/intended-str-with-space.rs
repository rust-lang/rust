//@ run-rustfix
fn main() {
    let roles = vec!["editor", "viewer"];
    println!("{}", roles.join(', ')); //~ ERROR: character literal may only contain one codepoint
}
