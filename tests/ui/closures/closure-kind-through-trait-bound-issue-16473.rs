//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
//@ check-pass
//@ edition: 2021

trait Once {}
impl<F: FnOnce(u32)> Once for F {}
struct CallOnce<F: Once>(F);

trait Mutable {}
impl<F: FnMut(u32)> Mutable for F {}
struct CallMut<F: Mutable>(F);

fn main() {
    // Both closures only read their captures, so we can call them through shared references.
    let text = String::new();
    let once = CallOnce(move |_| { let _ = text.len(); });
    (once.0)(1);
    (once.0)(2);

    let text = String::new();
    let mutable = CallMut(move |_| { let _ = text.len(); });
    (mutable.0)(1);
}
