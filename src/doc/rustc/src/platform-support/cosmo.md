# `aarch64-unknown-cosmo`
# `x86_64-unknown-cosmo`

**Tier: 3**

Target for programs using [Cosmopolitan libc].

Produces [Actually Portable Executable] binaries that can run on Linux, Mac,
Windows, FreeBSD, OpenBSD, NetBSD, and bare metal. An APE is a single file that
is simultaneously a valid Windows Portable Executable (PE), POSIX shell script,
and flat x86 binary.

[Cosmopolitan libc]: https://jart.dev/cosmopolitan/index.html
[Actually Portable Executable]: https://github.com/jart/cosmopolitan/blob/master/ape/specification.md

## Target maintainers

[@Jules-Bertholet](https://github.com/Jules-Bertholet)

## Requirements

This target is cross-compiled. It needs
[`aarch64-unknown-cosmo-cc`/`x86_64-unknown-cosmo-cc`][Cosmopolitan toolchain]
as linker (currently targeting version 5.x). There is not yet support for `std`.
There is currently no default allocator, but it's possible to use `alloc` by
supplying an allocator.

The `target_os` of the target is `cosmo`. It is `unix`.

The `x86_64` target produces APE executables directly. The `aarch64` target
currently produces ELFs that can be converted to APEs via the `apelink` program
shipped with the Cosmopolitan toolchain; however, this may change in the future.

## Building Rust programs

Rust does not yet ship pre-compiled artifacts for this target. To compile for
this target, you will either need to build Rust with the target enabled (see
"Building the target" above), or build your own copy of `core` by using
`build-std` or similar.

## Testing

Binaries will run anywhere an [APE][Actually Portable Executable] can.

## Cross-compilation toolchains and C code

Compatible C code can be built with the [Cosmopolitan toolchain].

[Cosmopolitan toolchain]: https://github.com/jart/cosmopolitan/tree/master/tool/cosmocc
