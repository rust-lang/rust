//@ check-pass
#![deny(unused_variables)]

#[derive(Clone, Copy)]
struct Point {
    x: i32,
    y: i32,
}

macro_rules! origin {
    ($base:expr) => {
        Point { x: 0, y: 0, ..$base }
    };
}

fn param(p: Point) -> Point {
    Point { x: 0, y: 0, ..p }
}

fn local() -> Point {
    let p = Point { x: 1, y: 1 };
    Point { x: 0, y: 0, ..p }
}

fn closure_param() -> Point {
    let f = |p: Point| Point { x: 0, y: 0, ..p };
    f(Point { x: 1, y: 1 })
}

fn not_captured() -> Point {
    let p = Point { x: 1, y: 1 };
    let f = || Point { x: 0, y: 0, ..p };
    f()
}

fn in_macro() -> Point {
    let p = Point { x: 1, y: 1 };
    let f = || origin!(p);
    f()
}

fn field(pair: (Point, i32)) -> Point {
    Point { x: 0, y: 0, ..pair.0 }
}

fn main() {
    let p = Point { x: 1, y: 1 };
    param(p);
    local();
    closure_param();
    not_captured();
    in_macro();
    field((p, 0));
}
