// This test ensures that if a tuple only has one argument, it always ends with a comma.
// It also checks that the `..` is correctly displayed.

#![crate_name = "foo"]

//@ has 'foo/fn.unpack.html' '//*[@class="rust item-decl"]' \
//      'pub fn unpack(((x, y),): ((u8, u8),)) -> u8'
pub fn unpack(((x, y),): ((u8, u8),)) -> u8 { x + y }
//@ has 'foo/fn.first.html' '//*[@class="rust item-decl"]' \
//      'pub fn first((x, ..): (u8, u8)) -> u8'
pub fn first((x, ..): (u8, u8)) -> u8 { x }
//@ has 'foo/fn.last.html' '//*[@class="rust item-decl"]' \
//      'pub fn last((.., x): (u8, u8)) -> u8'
pub fn last((.., x): (u8, u8)) -> u8 { x }
//@ has 'foo/fn.only_dotdot.html' '//*[@class="rust item-decl"]' \
//      'pub fn only_dotdot((..,): (u8, u8)) -> u8'
pub fn only_dotdot((..): (u8, u8)) -> u8 { 0 }
