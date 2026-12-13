# `whole-program-collection`

This flag defers all lowering to native code until compilation an executable crate,
at which point all code reachable from main is compiled as part of that crate's build.
This commonly produces smaller binaries, because all instantiation is done at once
instead of perhaps being duplicated across the build graph.

In general, the most effective way to use this flag is with LTO.
Setting codegen-units=1 should be superfluous, and will tend to cause compilation
time and memory to grow significantly.

The current implementation has a few limitations:
* It can only be used to compile rlib and executable crates.
* It is incompatible with some uses of `sym` in `global_asm!`.
* The standard library must be recompiled with the flag.

This flag is treated as a target modifier; it does not change ABI in the traditional
sense, but it changes which crate in the build is responsible for compiling statics,
and all crates in the build must agree on that for compilation to be correct.
