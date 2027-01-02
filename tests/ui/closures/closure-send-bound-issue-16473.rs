//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver

use std::rc::Rc;

trait Handler {}
impl<F: Fn(u32) -> u32> Handler for F {}

fn register(_: impl Handler + Send) {}

fn main() {
    let capture = Rc::new(1);
    register(move |x| { //~ ERROR cannot be sent between threads safely
        let _ = &capture;
        x.reverse_bits()
    });
}
