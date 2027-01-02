//@ run-rustfix
// Issue #53839.
#![allow(unused)]
fn show(params: &[&str]) {
    print!("{:#?}", params);
}

fn assemble(var: Option<String>) {
    let mut a = vec!["❤️", "rustlang"];

    if let Some(v) = var {
        a.push(&v); //~ ERROR: `v` does not live long enough
    }

    show(&a)
}

fn main() {
    assemble(Some(String::from("🙂")))
}
