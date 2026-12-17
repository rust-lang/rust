//@ no-prefer-dynamic
//@ needs-offload
//@ check-fail
//@ compile-flags: -Zunstable-options -Zoffload=LibOffload -Clto=fat

//~? ERROR: `-Zoffload=LibOffload` requires using `-Zoffload=Host`

fn main() {}
