fn a(_a: u32, _b: u32, _c: u32) {}

fn main() {
    a( //~ ERROR function takes
        10,
        20,
        30,
        50,
    )
}
