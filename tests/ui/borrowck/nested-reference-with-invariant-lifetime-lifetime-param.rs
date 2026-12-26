// Issue #88777.
struct B<'a> {
    val: &'a str,
}

fn foo<'f>(msg: &'f mut B<'f>) -> String {
    msg.val.to_string()
}

fn main() {
    let s = "hello".to_string();
    let mut b = B { val: s.as_str() };
    foo(&mut b);
    drop(b); //~ ERROR: cannot move out of `b`
}
