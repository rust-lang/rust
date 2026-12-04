//@ edition:2024
//@ check-pass

#![feature(pattern_types_syntax, forced_keywords, pattern_type_range_trait, const_trait_impl)]

fn main() {
    let _ = |_: u32 k#is 0..10| 1;
}
