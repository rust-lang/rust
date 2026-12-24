struct Struct;

impl Struct {
    fn box_box_ref_Struct(
        self: impl FnMut(Box<impl FnMut(&mut Self)>),
        //~^ ERROR: nested `impl Trait` is not allowed
        //~| ERROR: invalid generic `self` parameter type: `impl FnMut(Box<impl FnMut(&mut Self)>)`
        //~| ERROR: `impl Trait` is not allowed in the parameters of `Fn` trait bounds
    ) -> &u32 {
        f //~ ERROR: cannot find value `f` in this scope
    }
}

fn main() {}
