//! Ensure that macros produce an error if fragment specifiers are missing.

macro_rules! used_arm {
    ( $( any_token $field_rust_type )* ) => {}; //~ ERROR missing fragment
}

macro_rules! used_macro_unused_arm {
    () => {};
    ( $name ) => {}; //~ ERROR missing fragment
}

macro_rules! unused_macro {
    ( $name ) => {}; //~ ERROR missing fragment
}

// Regression test for <https://github.com/rust-lang/rust/issues/166848>
macro_rules! nothing_after_colon {
    ( $name: ) => {}; //~ ERROR missing fragment
}

macro_rules! accidental_dollar_prefix {
    ( $test:$tt ) => {}; //~ ERROR missing fragment
}

macro_rules! accidental_dollar_prefix_in_repetition {
    ( $($test:$tt),* ) => {}; //~ ERROR missing fragment
}

fn main() {
    used_arm!();
    used_macro_unused_arm!();
}
