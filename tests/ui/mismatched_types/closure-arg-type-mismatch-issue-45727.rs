//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@[old] run-rustfix
fn main() {
    let _ = (-10..=10).find(|x: i32| x.signum() == 0);
    //~^ ERROR type mismatch in closure arguments
    let _ = (-10..=10).find(|x: &&&i32| x.signum() == 0);
    //~^ ERROR type mismatch in closure arguments
}
