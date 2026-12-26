//@ edition:future
//@ compile-flags: -Z unstable-options

#![feature(pattern_types_syntax, pattern_types, pattern_type_range_trait, const_trait_impl)]

fn test_raw_is_rejected() {
    let _: u32 r#is 1..;
    //~^ ERROR expected one of `!`, `(`, `+`, `::`, `;`, `<`, or `=`, found `r#is`

}

fn test_unparen_top_level_or_rejected() {
    let _: i8 is ..0 | 1..;
    //~^ ERROR expected one of `;` or `=`, found `|`
}

fn test_cast_is_rejected_as_a_type() {
    let _ = 1u32 as u32 is 1..;
    //~^ ERROR expected one of `!`, `(`, `.`, `::`, `;`, `<`, `?`, or `else`, found `is`
}

fn main() {

}
