//@ check-pass
//@ aux-build:reexport-pruning-aux.rs

// Regression test for pruning non-public `module_children_reexports` from crate metadata
// (https://github.com/rust-lang/rust/issues/167426). Verifies that cross-crate macro
// expansion continues to resolve re-exports visible through opaque (`decl_macro`) and
// semi-opaque (`macro_rules!`) macros.

extern crate reexport_pruning_aux;

fn main() {
    let (_s1, v1) = reexport_pruning_aux::read_parent_and_local!();
    let v2 = reexport_pruning_aux::n::via_pub_crate_mod!();
    let _s2 = reexport_pruning_aux::api::via_aliased_hidden_mod!();
    let v3 = reexport_pruning_aux::call_transitive_opaque_macro!();
    let v4 = reexport_pruning_aux::call_via_dollar_crate!();
    let _ = v1 + v2 + v3 + v4;
}
