//@ check-pass
#![crate_type = "lib"]
#![warn(unused_attributes)]
#![allow(linker_messages)]
//~^ WARN unused attribute

#[allow(linker_messages)]
//~^ WARN allow(linker_messages) is ignored unless specified at crate level
fn foo() {}

fn on_macro() {
    #[allow(linker_messages)]
    //~^ WARN allow(linker_messages) is ignored unless specified at crate level
    //~| WARN the `allow` attribute cannot be used on macro calls
    println!();
}
