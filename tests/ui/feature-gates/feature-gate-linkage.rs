extern "C" {
    #[linkage = "extern_weak"] static foo: ();
    //~^ ERROR: the `linkage` attribute is experimental and not portable
}

fn main() {}
