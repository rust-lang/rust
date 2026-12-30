//@ revisions: local domain global cdylib mixed inherited
//@[local] compile-flags: -Zcoherence-mode=crate --crate-type=staticlib
//@[domain] compile-flags: -Zcoherence-mode=domain=g --crate-type=staticlib
//@[global] compile-flags: -Zcoherence-mode=global --crate-type=staticlib
//@[cdylib] compile-flags: -Zcoherence-mode=domain=g --crate-type=cdylib
//@[mixed] compile-flags: -Zcoherence-mode=domain=g --crate-type=rlib,staticlib
//@[inherited] compile-flags: -Zcoherence-mode=crate --crate-type=staticlib
//@[inherited] aux-build: other_domain.rs
//@[local] check-pass

// For coherence domains, we *defer* checking for impl overlaps. This means that
// we can't allow extended coherence in crates that are used as native libraries.
// For now, error unless a crate type is a binary or an rlib.

#[cfg(inherited)]
extern crate other_domain;

//[domain,global,cdylib,mixed,inherited]~? ERROR coherence domains currently support only
