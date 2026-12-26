fn test<T: #[meow] Sized>()
//~^ error: attributes on trait bounds are experimental
//~| error: no attributes on bounds are supported yet
where
    T: #[meow] Sized,
    //~^ error: attributes on trait bounds are experimental
    //~| error: no attributes on bounds are supported yet
    T: #[meow] Fn(),
    //~^ error: attributes on trait bounds are experimental
    //~| error: no attributes on bounds are supported yet
{}

fn main() {}
