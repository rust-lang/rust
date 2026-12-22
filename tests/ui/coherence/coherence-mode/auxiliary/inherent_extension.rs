//@ revisions: domain global binary library
//@[binary] compile-flags: -Zcoherence-mode=domain=g
//@[library] compile-flags: -Zcoherence-mode=domain=g
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs
//@ no-prefer-dynamic

#![crate_type = "rlib"]

extern crate domain_base;

impl domain_base::Key {
    pub fn added(&self) -> u8 {
        1
    }
}

impl domain_base::Generic<u8> {
    pub fn distinct(&self) -> u8 {
        self.0
    }
}

impl domain_base::Generic<u16> {
    pub fn distinct(&self) -> u16 {
        self.0
    }
}

// The methods are disjoint until a sibling implements DomainTrait for u8.
impl<T: domain_base::DomainTrait> domain_base::Generic<T> {
    pub fn conditional(&self) -> u8 { 0 }
}

impl domain_base::Generic<u8> {
    pub fn conditional(&self) -> u8 { 1 }
}
