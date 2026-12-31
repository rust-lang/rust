struct S;
impl S {
    fn foo(&self) {}
}

fn main() {
    let x = 1;
    x.abs(); //~ ERROR: can't call method `abs`
    let y = S;
    y.foo(); // ok
    let a = { 1; };
    let b = a;
    let c = { b };
    c.abs(); //~ ERROR: no method named `abs` found for unit type
    let d = { S; };
    d.foo(); //~ ERROR: no method named `foo` found for unit type
    d.bar(); //~ ERROR: no method named `bar` found for unit type
    let e = { vec![1, 2, 3]; };
    e.len(); //~ ERROR: no method named `len` found for unit type
}
