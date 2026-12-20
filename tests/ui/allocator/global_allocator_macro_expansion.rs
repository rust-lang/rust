//@check-pass
//@ compile-flags: -Zunpretty=expanded
#[global_allocator]
static S: std::alloc::System = std::alloc::System;
