//@ revisions: domain global
//@[domain] compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ aux-build: domain_base.rs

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
