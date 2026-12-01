//@ compile-flags: --dap
// Replacing one source's breakpoints must not disturb another source's.
include!("auxiliary/dap_breakpoints_other_source_helper.rs");

fn main() {
    helper_add(1);
}
