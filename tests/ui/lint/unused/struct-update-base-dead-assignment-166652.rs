#![deny(unused_assignments)]

#[derive(Clone, Copy)]
struct Point {
    x: i32,
    y: i32,
}

fn overwritten_before() -> Point {
    let mut p = Point { x: 1, y: 1 }; //~ ERROR value assigned to `p` is never read
    p = Point { x: 2, y: 2 };
    Point { x: 0, y: 0, ..p }
}

fn overwritten_after(mut p: Point) -> Point {
    let q = Point { x: 0, y: 0, ..p };
    p = Point { x: 2, y: 2 }; //~ ERROR value assigned to `p` is never read
    q
}

struct Pair {
    a: Point,
    b: i32,
}

fn overwritten_in_later_field(mut p: Point) -> Pair {
    Pair {
        a: Point { x: 0, y: 0, ..p },
        b: {
            p = Point { x: 2, y: 2 }; //~ ERROR value assigned to `p` is never read
            0
        },
    }
}

fn maybe_overwritten(b: bool) -> Point {
    let mut p = Point { x: 1, y: 1 };
    if b {
        p = Point { x: 2, y: 2 };
    }
    Point { x: 0, y: 0, ..p }
}

fn main() {
    overwritten_before();
    overwritten_after(Point { x: 1, y: 1 });
    overwritten_in_later_field(Point { x: 1, y: 1 });
    maybe_overwritten(true);
}
