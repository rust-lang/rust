# `alpha-unknown-linux-gnu`

**Tier: 3**

Little-endian, 64-bit DEC Alpha GNU/Linux userspace, using the GCC codegen backend.

## Target maintainers

- [Magnus Lindholm (@linmag7)](https://github.com/linmag7)

## Requirements

The minimum CPU is EV56 (21164A), which includes the BWX byte and word instructions.
The target supports cross-compiling `core` for `#![no_std]` programs. Rust does not
distribute host tools or prebuilt target libraries for it.

| Compiler flag | `cfg(target_feature = "ev6")` | Code generation |
| --- | --- | --- |
| `-Ctarget-feature=+ev6` | set | EV56 (default CPU) |
| `-Ctarget-cpu=ev6` | unset | EV6 |
| Both flags | set | EV6 |

The minimum supported runtime kernel is Linux 7.3 with Alpha floating-point
software completion enabled (`CONFIG_MATHEMU`). Older kernels may work with both
the [denormal operand fix] and the [floating-point exception status fix] backported.

[denormal operand fix]: https://git.kernel.org/linus/49672d026cc4773608e1222b69b29fd70f41336b
[floating-point exception status fix]: https://git.kernel.org/linus/bcfe3187412e342b4619efb92c945f073855ebc0

Rust code is compiled with `-mieee` automatically. C code that relies on IEEE
subnormal, NaN or infinity behavior needs `-mieee` too.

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

The second library must generate Alpha code.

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
```

From the Rust checkout, build the host compiler, then the Alpha libraries:

```sh
./x build --stage 1 compiler/rustc
./x build --stage 1 --target alpha-unknown-linux-gnu library/core library/compiler-builtins/compiler-builtins
```

[building]: https://rustc-dev-guide.rust-lang.org/building/how-to-build-and-run.html

## Building Rust programs

For example, save this function as `add.rs`:

```rust,ignore (compiled for Alpha and linked with the C caller below)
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
    -O add.rs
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
