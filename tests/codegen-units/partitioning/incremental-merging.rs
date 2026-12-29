//@ incremental
//@ compile-flags: -Copt-level=0 -Ccodegen-units=3

#![crate_type = "rlib"]

// This test makes sure that merging of CGUs works deterministically with
// incremental compilation using stable hash bucketing on each module's
// `DefPathHash`, independent of `size_estimate()` and `-Zhuman-readable-cgu-names`.
//
// With 4 modules and codegen-units=3, incremental hash-bucket merging groups
// `aaa` with `ddd` and `bbb` with `ccc`.

pub mod aaa {
    //~ MONO_ITEM fn aaa::foo @@ incremental_merging-aaa--incremental_merging-ddd[External]
    pub fn foo(a: u64) -> u64 {
        a + 1
    }
}

pub mod bbb {
    //~ MONO_ITEM fn bbb::foo @@ incremental_merging-bbb--incremental_merging-ccc[External]
    pub fn foo(a: u64, b: u64) -> u64 {
        a + b + 1
    }
}

pub mod ccc {
    //~ MONO_ITEM fn ccc::foo @@ incremental_merging-bbb--incremental_merging-ccc[External]
    pub fn foo(a: u64, b: u64, c: u64) -> u64 {
        a + b + c + 1
    }
}

pub mod ddd {
    //~ MONO_ITEM fn ddd::foo @@ incremental_merging-aaa--incremental_merging-ddd[External]
    pub fn foo(a: u64, b: u64, c: u64, d: u64) -> u64 {
        a + b + c + d + 1
    }
}
