//@ revisions: local domain global
//@[local] compile-flags: -Zcoherence-mode=domain=g
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs

extern crate domain_base;

impl domain_base::Value for u8 {
    fn f(&self) -> u32 {
        1
    }
}
