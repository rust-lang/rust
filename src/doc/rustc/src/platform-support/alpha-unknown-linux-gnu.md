# `alpha-unknown-linux-gnu`

**Tier: 3**

Little-endian, 64-bit DEC Alpha GNU/Linux userspace, using the GCC codegen backend.

## Target maintainers

- [Magnus Lindholm (@linmag7)](https://github.com/linmag7)

## Requirements

The minimum CPU is EV56 (21164A), which includes the BWX byte and word instructions.
The target supports cross-compiling `core` for `#![no_std]` programs. Rust does not
distribute host tools or prebuilt target libraries for it.

The minimum supported kernel is Linux 7.3 with Alpha floating-point software
completion enabled. Older kernels may work with both Alpha floating-point fixes
backported. Compile C code that relies on IEEE subnormal, NaN or infinity
behavior with `-mieee` as well. Linking with Rust does not change how GCC
compiled floating-point operations in a C object.

The object format is 64-bit ELF. `extern "C"` uses the Alpha Linux C ABI,
derived from the [Tru64 UNIX Calling Standard for Alpha Systems][calling-standard].

[calling-standard]: https://openwatcom.org/ftp/devel/docs/alpha%20calling%20standard.pdf

## Building the target

On x86_64 GNU/Linux, start with the usual [rustc build prerequisites][building].
Install Alpha GNU binutils and an Alpha GNU/Linux cross GCC configured with a
glibc sysroot. Put the cross tools on `PATH`. The GCC backend also needs
compatible builds of `libgccjit.so` that run on x86_64. Arrange them under a
single directory, for example:

```text
/path/to/jit/x86_64-unknown-linux-gnu/x86_64-unknown-linux-gnu/libgccjit.so
/path/to/jit/x86_64-unknown-linux-gnu/alpha-unknown-linux-gnu/libgccjit.so
```

The second library must generate Alpha code. The tested backend includes the
[Alpha changes tracked in rustc_codegen_gcc#742][backend] for CPU selection,
inline assembly registers and reporting `f128` support.

Add these settings to `bootstrap.toml`, adjusting paths and tool names for
your installation:

```toml
[rust]
download-rustc = false
codegen-backends = ["llvm", "gcc"]

[gcc]
download-ci-gcc = false
libgccjit-libs-dir = "/path/to/jit"

[target.alpha-unknown-linux-gnu]
cc = "alpha-unknown-linux-gnu-gcc"
ar = "alpha-unknown-linux-gnu-ar"
linker = "alpha-unknown-linux-gnu-gcc"
rustflags = ["-Cllvm-args=-mieee", "-Cpanic=abort"]
```

From the Rust checkout, build the host compiler, then the Alpha libraries:

```sh
./x build --stage 1 compiler/rustc
export CG_GCCJIT_LIBRARY_PATH=/path/to/jit/x86_64-unknown-linux-gnu/alpha-unknown-linux-gnu/libgccjit.so
./x build --stage 1 --target alpha-unknown-linux-gnu library/core library/compiler-builtins/compiler-builtins
```

[building]: https://rustc-dev-guide.rust-lang.org/building/how-to-build-and-run.html
[backend]: https://github.com/rust-lang/rustc_codegen_gcc/issues/742

## Building Rust programs

For example, save this function as `add.rs`:

```rust,ignore
#![no_std]

#[unsafe(no_mangle)]
pub extern "C" fn alpha_add(x: u64, y: u64) -> u64 {
    x.wrapping_add(y)
}
```

Use the stage-1 compiler to emit an object that an Alpha C program can link:

```sh
build/x86_64-unknown-linux-gnu/stage1/bin/rustc --edition=2024 \
    --target alpha-unknown-linux-gnu --crate-type=lib --emit=obj \
    -Cpanic=abort -Cllvm-args=-mieee -O add.rs
```

## Testing

Copy the linked executable to an EV56 or later Alpha Linux machine and run it
there. An EV67 AlphaServer ES40 has been used to test calls between native GCC
and cross-compiled Rust, including aggregate arguments and returns.

## Cross-compilation toolchains and C code

Using `add.o` from the example above, a minimal C caller is:

```c
#include <stdint.h>
extern uint64_t alpha_add(uint64_t, uint64_t);

int main(void) {
    return alpha_add(40, 2) != 42;
}
```

Save it as `main.c` and link with the Alpha GCC driver:

```sh
alpha-unknown-linux-gnu-gcc -mcpu=ev56 -mieee -no-pie main.c add.o -o check-add
```

On the Alpha machine, `./check-add` exits successfully if the result is 42.
