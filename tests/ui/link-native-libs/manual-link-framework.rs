//@ ignore-apple
//@ compile-flags:-l framework=foo --emit=link

fn main() {}

//~? ERROR library kind `framework` is only supported on Apple targets
