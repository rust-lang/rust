//@ compile-flags: -Zassumptions-on-binders=constraints -Znext-solver=globally
//@ check-pass

// We used to use `make_eqregions` under abby to unify regions.
// That function also added old constraints which was not expected and caused
// ICE previously.

fn f(_: &u8) {}
fn foo() -> fn(&u8) {
    match true {
        true => f,
        false => f,
    }
}

fn main() {}
