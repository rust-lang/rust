//! Regression test for #139872
//! KnownPanicsLint used to assert ABI compatibility in the interpreter,
//! which ICEs with unsized statics. This also caused an ICE during MIR
//! optimizations, which is why we're using `--emit=link`.

//@ compile-flags: --emit=link

enum E {
    V16(u16),
    V32(u32),
}

static C: (E, u16, str) = (E::V16(0xDEAD), 0x600D, 0xBAD);
//~^ ERROR the size for values of type `str` cannot be known
//~| ERROR mismatched types
//~| ERROR the size for values of type `str` cannot be known

pub fn main() {
    let (_, n, _) = C;
}
