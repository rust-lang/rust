fn foo(_: u32) {}

macro_rules! item {
    () => { foo };
}

fn main() {
    let _ = &foo as *const fn(u64);
    //~^ ERROR casting

    let f = &foo;
    let _ = f as *const fn(u32);
    //~^ ERROR casting

    let _ = &item!() as *const fn(u32);
    //~^ ERROR casting

    let local = foo;
    let _ = &local as *const fn(u32);
    //~^ ERROR casting

    let _ = &foo as *mut fn(u32);
    //~^ ERROR casting

    let _ = &mut foo as *const fn(u32);
    //~^ ERROR casting
}
