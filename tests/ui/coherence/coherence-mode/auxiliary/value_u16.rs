//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=domain=g
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs
//@ no-prefer-dynamic

#![crate_type = "rlib"]

extern crate domain_base;

impl domain_base::Value for u16 {
    fn f(&self) -> u32 {
        3
    }
}
