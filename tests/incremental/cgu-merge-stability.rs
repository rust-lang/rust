// Test that editing a function body or adding a new module does not cause
// unrelated CGUs to be re-merged and invalidated when `#modules > codegen-units`.

//@ revisions: bpass1 bpass2 bpass3
//@ compile-flags: -Z query-dep-graph -C codegen-units=6 -C opt-level=0
//@ ignore-backends: gcc

#![feature(rustc_attrs)]
#![crate_type = "rlib"]

// With 8 modules (`m0`..`m7`) and `codegen-units=6`, hash-bucket incremental
// merging leaves `m0` and `m1` as standalone CGUs.
//
// In `bpass2`, growing `m0`'s body must re-codegen `m0` while reusing `m1`.
#![rustc_partition_codegened(module = "cgu_merge_stability-m0", cfg = "bpass2")]
#![rustc_partition_reused(module = "cgu_merge_stability-m1", cfg = "bpass2")]

// In `bpass3`, adding `m_extra` only affects its own bucket (`m0`), so
// unrelated CGUs such as `m1` remain reused.
#![rustc_partition_reused(module = "cgu_merge_stability-m1", cfg = "bpass3")]

pub mod m0 {
    pub fn f(x: u64) -> u64 {
        #[cfg(bpass1)]
        {
            x.wrapping_add(1)
        }
        #[cfg(any(bpass2, bpass3))]
        {
            x.wrapping_add(1)
                .wrapping_mul(3)
                .wrapping_add(5)
                .wrapping_mul(7)
                .wrapping_add(9)
                .wrapping_mul(11)
                .wrapping_add(13)
                .wrapping_mul(15)
                .wrapping_add(17)
                .wrapping_mul(19)
        }
    }
}

pub mod m1 {
    pub fn f(x: u64) -> u64 {
        x.wrapping_add(2).wrapping_mul(3)
    }
}

pub mod m2 {
    pub fn f(x: u64) -> u64 {
        x.wrapping_add(3).wrapping_mul(4)
    }
}

pub mod m3 {
    pub fn f(x: u64) -> u64 {
        x.wrapping_add(4).wrapping_mul(5).wrapping_add(6)
    }
}

pub mod m4 {
    pub fn f(x: u64) -> u64 {
        x.wrapping_add(5).wrapping_mul(6).wrapping_add(7).wrapping_mul(8)
    }
}

pub mod m5 {
    pub fn f(x: u64) -> u64 {
        x.wrapping_add(6).wrapping_mul(7).wrapping_add(8).wrapping_mul(9).wrapping_add(10)
    }
}

pub mod m6 {
    pub fn f(x: u64) -> u64 {
        x.wrapping_add(7).wrapping_mul(8)
    }
}

pub mod m7 {
    pub fn f(x: u64) -> u64 {
        x.wrapping_add(8).wrapping_mul(9)
    }
}

#[cfg(bpass3)]
pub mod m_extra {
    pub fn f(x: u64) -> u64 {
        x.wrapping_add(99)
    }
}
