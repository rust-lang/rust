fn foo<'a>(v: &'a mut Vec<&'a str>, s: &'a str) {
    v.push(s);
}

fn main () {
    let mut v = Vec::new();
    let s = "abc";
    foo(&mut v, s);
    println!("{:?}", v); //~ ERROR: cannot borrow `v` as immutable
}
