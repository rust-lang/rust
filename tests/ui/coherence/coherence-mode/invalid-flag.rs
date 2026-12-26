//@ revisions: missing_domain empty_domain global_domain
//@[missing_domain] compile-flags: -Zcoherence-mode=domain
//@[empty_domain] compile-flags: -Zcoherence-mode=domain=
//@[global_domain] compile-flags: -Zcoherence-mode=domain=global
//@ failure-status: 1

fn main() {}

//[missing_domain]~? ERROR incorrect value `domain` for unstable option `coherence-mode`
//[empty_domain]~? ERROR incorrect value `domain=` for unstable option `coherence-mode`
//[global_domain]~? ERROR incorrect value `domain=global` for unstable option `coherence-mode`
