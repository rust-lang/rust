//@ revisions: rpass1 rpass2 rpass3
//@ compile-flags: -Zquery-dep-graph -Zincremental-verify-ich -Zincremental-ignore-spans -Csymbol-mangling-version=v0
//@ ignore-backends: gcc

#![feature(rustc_attrs)]

#![rustc_partition_codegened(module = "v0_symbol_order_cgu_reuse-x", cfg = "rpass2")]
#![rustc_partition_reused(module = "v0_symbol_order_cgu_reuse-y", cfg = "rpass2")]
#![rustc_partition_reused(module = "v0_symbol_order_cgu_reuse-x", cfg = "rpass3")]
#![rustc_partition_reused(module = "v0_symbol_order_cgu_reuse-y", cfg = "rpass3")]

mod x {
    struct Item;

    #[inline(never)]
    fn generic<T>(value: u32) -> u32 {
        std::hint::black_box(value)
    }

    #[inline(never)]
    pub fn compute() -> u32 {
        #[cfg(rpass1)]
        let value = 10;

        #[cfg(any(rpass2, rpass3))]
        let value = 20;

        generic::<(Item, Item)>(value)
            + generic::<(Item, u32)>(value)
    }
}

mod y {
    struct Item;

    #[inline(never)]
    fn generic<T>(value: u32) -> u32 {
        std::hint::black_box(value)
    }

    #[inline(never)]
    pub fn compute() -> u32 {
        generic::<(Item, Item)>(3)
            + generic::<(Item, u64)>(4)
    }
}

fn main() {
    let x = x::compute();
    let y = y::compute();

    #[cfg(rpass1)]
    assert_eq!(x, 20);

    #[cfg(any(rpass2, rpass3))]
    assert_eq!(x, 40);

    assert_eq!(y, 7);
}
