fn r<r#fn>() {}
//~^ WARN type parameter `r#fn` should have an upper camel case name

fn main() {
    r();
    //~^ ERROR type annotations needed
}
