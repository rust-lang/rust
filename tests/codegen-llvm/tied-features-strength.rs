// ignore-tidy-linelength
//@ add-minicore
//@ revisions: ENABLE_SVE DISABLE_SVE DISABLE_NEON ENABLE_NEON ENABLE_SVE_EXT DISABLE_SVE_EXT
//@ compile-flags: --crate-type=rlib
//@ needs-llvm-components: aarch64

// Rust made SVE require neon.
//@ [ENABLE_SVE] compile-flags: --target=aarch64-unknown-linux-gnu
//@ [ENABLE_SVE] compile-flags: -C target-feature=+sve -Copt-level=0
// ENABLE_SVE: attributes #0
// ENABLE_SVE-SAME: +neon
// ENABLE_SVE-SAME: +sve

// However, disabling SVE does not disable neon.
//@ [DISABLE_SVE] compile-flags: --target=aarch64-unknown-linux-gnu
//@ [DISABLE_SVE] compile-flags: -C target-feature=-sve -Copt-level=0
// DISABLE_SVE: attributes #0
// DISABLE_SVE-NOT: -neon
// DISABLE_SVE-SAME: -sve

// OTOH, neon fn `fp-armv8` are fully tied; toggling neon must toggle `fp-armv8` the same way.
// Use the softfloat target as neon is a required feature on hardfloat targets
//@ [DISABLE_NEON] compile-flags: --target=aarch64-unknown-none-softfloat
//@ [DISABLE_NEON] compile-flags: -C target-feature=-neon -Copt-level=0
// DISABLE_NEON: attributes #0
// DISABLE_NEON-SAME: -neon
// DISABLE_NEON-SAME: -fp-armv8

//@ [ENABLE_NEON] compile-flags: --target=aarch64-unknown-linux-gnu
//@ [ENABLE_NEON] compile-flags: -C target-feature=+neon -Copt-level=0
// ENABLE_NEON: attributes #0 = { {{.*}} "target-features"="{{((\+outline-atomics,?)|(\+v8a,?)|(\+fp-armv8,?)|(\+neon,?))*}}" }

// Rust made sve2-* extensions require sve2
//@ [ENABLE_SVE_EXT] compile-flags: --target=aarch64-unknown-linux-gnu -Copt-level=0
//@ [ENABLE_SVE_EXT] compile-flags: -C target-feature=+sve2-aes,+sve2-sha3,+sve2-sm4,+sve2-bitperm
// ENABLE_SVE_EXT: attributes #0
// ENABLE_SVE_EXT-SAME: +sve2
// ENABLE_SVE_EXT-SAME: +sve-aes
// ENABLE_SVE_EXT-SAME: +sve-sha3
// ENABLE_SVE_EXT-SAME: +sve-sm4
// ENABLE_SVE_EXT-SAME: +sve-bitperm

// However, disabling sve2-* does not disable sve2.
//@ [DISABLE_SVE_EXT] compile-flags: --target=aarch64-unknown-linux-gnu -Copt-level=0
//@ [DISABLE_SVE_EXT] compile-flags: -C target-feature=-sve2-aes,-sve2-sha3,-sve2-sm4,-sve2-bitperm
// DISABLE_SVE_EXT: attributes #0 = { {{.*}}"target-features"="{{[^"]*}}-sve-aes,-sve-sha3,-sve-sm4,-sve-bitperm"
// DISABLE_SVE_EXT-NOT: sve2

#![feature(no_core, lang_items)]
#![no_core]

extern crate minicore;
use minicore::*;

pub fn test() {}
