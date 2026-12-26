include!("lib.rs");

// Compiled as both rlib and staticlib to keep the `#[used]` static external,
// so LLVM emits `/INCLUDE:` for it in `.drectve` on MSVC.
#[used]
#[link_section = ".CRT$XCT"]
static INITIALIZER: extern "C" fn() = {
    extern "C" fn initialize() {}
    initialize
};
