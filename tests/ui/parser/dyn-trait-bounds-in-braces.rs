//@ edition:2021

fn auto_traits(_: &dyn {Send + Sync}) {}
//~^ ERROR incorrect braces around trait bounds

fn single_bound(_: &dyn {Send}) {}
//~^ ERROR incorrect braces around trait bounds

fn with_lifetime(_: Box<dyn {Send + 'static}>) {}
//~^ ERROR incorrect braces around trait bounds

fn raw_pointer(_: *const dyn {Send}) {}
//~^ ERROR incorrect braces around trait bounds

fn fn_pointer_return(_: fn() -> dyn {Send}) {}
//~^ ERROR incorrect braces around trait bounds

fn nested_ref(_: &&dyn {Send}) {}
//~^ ERROR incorrect braces around trait bounds

fn ref_in_generic_arg(_: Vec<&'static dyn {Send}>) {}
//~^ ERROR incorrect braces around trait bounds

fn main() {}
