#![feature(gpu_offload)]

// `no_mangle`, so `olGetSymbol` finds `kernel` from `kernel.c`.
#[unsafe(no_mangle)]
pub fn kernel() {}

fn main() {
    core::offload::offload!(kernel = kernel, args = ());
}
