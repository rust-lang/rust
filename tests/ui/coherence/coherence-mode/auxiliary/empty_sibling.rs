//@ revisions: local domain global
//@ compile-flags: -Zcoherence-mode=domain=g
//@[global] compile-flags: -Zcoherence-mode=global
//@ no-prefer-dynamic

#![crate_type = "rlib"]
