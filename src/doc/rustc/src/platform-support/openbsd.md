# \*-unknown-openbsd

**Tier: 3**

[OpenBSD] multi-platform 4.4BSD-based UNIX-like operating system.

[OpenBSD]: https://www.openbsd.org/

The target names follow this format: `$ARCH-unknown-openbsd`, where `$ARCH` specifies the target processor architecture. The following targets are currently defined:

|          Target name           | C++ library | OpenBSD Platform |
|--------------------------------|-------------|------------------|
| `aarch64-unknown-openbsd`      | libc++      | [64-bit ARM systems](https://www.openbsd.org/arm64.html)  |
| `i686-unknown-openbsd`         | libc++      | [Standard PC and clones based on the Intel i386 architecture and compatible processors](https://www.openbsd.org/i386.html) |
| `powerpc64-unknown-openbsd`    | libc++      | [IBM POWER-based PowerNV systems](https://www.openbsd.org/powerpc64.html) |
| `riscv64gc-unknown-openbsd`    | libc++      | [64-bit RISC-V systems](https://www.openbsd.org/riscv64.html) |
| `sparc64-unknown-openbsd`      | libc++      | [Sun UltraSPARC and Fujitsu SPARC64 systems](https://www.openbsd.org/sparc64.html) |
| `x86_64-unknown-openbsd`       | libc++      | [AMD64-based systems](https://www.openbsd.org/amd64.html) |

Note that all OS versions are *major* even if using X.Y notation (`6.8` and `6.9` are different major versions) and could be binary incompatibles (with breaking changes).

<!--
Whenever a new OpenBSD version releases, the following is in order:

- Update `compiler/rustc_target/src/spec/mod.rs` by updating the `Env`
  variant used for OpenBSD versions.
    - This may potentially need adding a new variant instead of updating
      the current one if OpenBSD deprecates support for some target
      architecture but we want to continue supporting it.

- Update `src/librustdoc/clean.rs` with a formatted string containing
  the new version.
-->

## Target Maintainers

[@semarie](https://github.com/semarie)

Further contacts:

- [lang/rust](https://cvsweb.openbsd.org/cgi-bin/cvsweb/ports/lang/rust/Makefile?rev=HEAD&content-type=text/x-cvsweb-markup) maintainer (see MAINTAINER variable)

Fallback to ports@openbsd.org, OpenBSD third parties public mailing-list (with openbsd developers readers)

## Requirements

These targets are natively compiled and could be cross-compiled. A C
compiler toolchain is required for the purposes of both building the
Rust toolchain and working binaries.

### Versioning

The `target_env` cfgs in OpenBSD targets reflect an OpenBSD version in
their string value. It is encoded as `openbsdx.y`, where `x.y` follows
upstream OpenBSD's release versioning scheme.

This version tracks the next unreleased OpenBSD version, which matches
the state of OpenBSD -current. It is not an indication of OpenBSD
support in a rustc version, nor of the host system's OpenBSD version.

Querying the value of this cfg for some OpenBSD target may be
accomplished through the following command.

```console
$ rustc --print cfg --target aarch64-unknown-openbsd | grep target_env
target_env="openbsd8.0"
```

If in need of reporting a value in the cfg reflecting an older OpenBSD
release, consider using an older rustc version or the `lang/rust`
package distributed in OpenBSD's ports collection.

## Building

The target can be built by enabling it for a `rustc` build.

```toml
[build]
target = ["$ARCH-unknown-openbsd"]

[target.$ARCH-unknown-openbsd]
cc = "$ARCH-openbsd-cc"
```

## Cross-compilation

These targets can be cross-compiled, but LLVM might not build out-of-box.

## Testing

The Rust testsuite could be run natively.

## Building Rust programs

Rust does not yet ship pre-compiled artifacts for these targets.
