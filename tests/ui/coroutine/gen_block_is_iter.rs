//@ revisions: next old
//@ ignore-compare-mode-next-solver (explicit revisions)
//@ edition: 2024
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass
#![feature(gen_blocks)]

fn foo() -> impl Iterator<Item = u32> {
    gen { yield 42 }
}

fn bar() -> impl Iterator<Item = i64> {
    gen { yield 42 }
}

fn baz() -> impl Iterator<Item = i32> {
    gen { yield 42 }
}

fn main() {}
