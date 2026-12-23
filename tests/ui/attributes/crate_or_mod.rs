//@ failure-status: 101
//@ normalize-stderr: "thread 'rustc'.*panicked.*:\n.*\n" -> ""
//@ normalize-stderr: ".*note: .*\n\n" -> ""
//@ rustc-env:RUST_BACKTRACE=0

#![feature(rustc_attrs)] //~ ERROR unequal targets found
#![rustc_dump_target]

fn main(){}
