//@ check-pass

#![deny(unused_parens)]

// A closure body that is a bitwise or keeps its parentheses: without them,
// the body's `|` reads like another closure pipe (#166783).
pub fn main() {
    let test_flags = [1u8, 2];
    let relevant_bits = test_flags.iter().fold(0, |acc, flag| (acc | flag));
    println!("{relevant_bits}");

    let _ = (0u8..4).fold(0, |acc, flag| (acc | flag));

    let closure = |a: u8, b: u8| (a | b);
    let _ = closure(1, 2);

    // A chain of bitwise ors is covered as well.
    let chain = |a: u8, b: u8, c: u8| (a | b | c);
    let _ = chain(1, 2, 4);
}
