//@ compile-flags: --dap
// A zero-based client sends and receives lines one lower than Priroda's canonical ones.

fn main() {
    let value = 1;
    let other = 2;
    let _ = value + other;
}
