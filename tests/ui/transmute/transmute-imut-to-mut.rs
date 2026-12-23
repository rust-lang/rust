// Tests that transmuting from &T to &mut T is Undefined Behavior.
//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@ [current] compile-flags: -Znext-solver=coherence
//@ [next] compile-flags: -Znext-solver
use std::mem::transmute;

fn main() {
    let _a: &mut u8 = unsafe { transmute(&1u8) };
    //~^ ERROR transmuting &T to &mut T is undefined behavior, even if the reference is unused, consider instead using an UnsafeCell
}
