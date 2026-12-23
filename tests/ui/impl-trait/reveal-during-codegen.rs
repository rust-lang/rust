//@ build-pass
//@ revisions: old next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

fn test() -> Option<impl Sized> {
    Some("")
}

fn main() {
    test();
}
