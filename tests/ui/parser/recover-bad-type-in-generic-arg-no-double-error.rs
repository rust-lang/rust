// Make sure a bad type in a generic argument reports only one error.

fn f(_: Vec<(&'static, u16)>) {}
//~^ ERROR expected type, found `,`

fn main() {}
