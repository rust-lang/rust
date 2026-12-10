# `x86_64-unknown-dragonfly`

**Tier: 3**

64-bit x86 DragonFly BSD.

## Target maintainers

- [@lileding](https://github.com/lileding)
- [@chitao1234](https://github.com/chitao1234)

## Requirements

This target supports the Rust standard library and host tools, including
`rustc` and Cargo. It uses the baseline x86-64 instruction set and produces
ELF binaries. The `extern "C"` calling convention follows the System V AMD64 ABI.

## Building the target

The Rust project does not distribute prebuilt toolchains for this target.
To build Rust natively, you need a compatible DragonFly BSD stage 0 compiler
and Cargo.

DragonFly BSD maintains [version-specific bootstrap scripts](https://github.com/DragonFlyBSD/rust-bootstrap-dragonfly).
These scripts fetch the bootstrap toolchain and Rust sources, apply downstream
patches, and build the toolchain on DragonFly BSD.

## Building Rust programs

On DragonFly BSD, install the `lang/rust` package as root:

```sh
pkg install rust
```

The package includes both `rustc` and Cargo. Native builds do not require
an explicit `--target` argument.

## Testing

Rust programs run natively on DragonFly BSD. Use `cargo test` to run a
project's tests.

To run the standard library tests from a Rust source tree configured for
a native DragonFly BSD build, run:

```sh
python3 x.py test --stage 1 library/std
```

## Cross-compilation toolchains and C code

For native builds, use the system C compiler (`cc`) to compile C code.
When cross-compiling, use a linker targeting x86-64 DragonFly BSD and a
matching sysroot with the DragonFly BSD headers, startup files, and libraries.
