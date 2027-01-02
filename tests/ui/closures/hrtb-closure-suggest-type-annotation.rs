//@ run-rustfix
//@ revisions: next old
//@[old] compile-flags: -Znext-solver=coherence
//@[next] compile-flags: -Znext-solver
// When a closure is passed where a higher-ranked `FnOnce` is expected, but the closure
// parameter has no explicit type annotation, the compiler should suggest adding one.
// See <https://github.com/rust-lang/rust/issues/141461>.

fn inner<F>(buf: &mut [u8], func: F) -> usize
where
    F: FnOnce(&mut [u8]) -> Result<usize, isize>,
{
    match func(buf) {
        Ok(n) => n,
        Err(e) => e as usize,
    }
}

fn outer<F>(buf: &mut [u8], func: F) -> usize
where
    F: FnOnce(&mut [u8]) -> Result<usize, isize>,
{
    let outer_closure = |buf| {
        match func(buf) {
            Ok(n) => {
                println!("OK: {n}");
                Ok(n)
            }
            Err(e) => {
                println!("ERR: {e}");
                Err(e)
            }
        }
    };

    inner(buf, outer_closure)
    //[old]~^ ERROR: implementation of `FnOnce` is not general enough
    //[old]~| ERROR: implementation of `FnOnce` is not general enough
    //[next]~^^^ ERROR: expected `FnOnce(&mut [u8])` signature, found `{closure
}

fn main() {
    let mut x = [0u8; 16];
    let res = outer(&mut x, |buf| {
        if buf.len() % 2 == 0 { Ok(buf.len()) } else { Err(buf.len() as isize) }
    });
    println!("{res:?}");
}
