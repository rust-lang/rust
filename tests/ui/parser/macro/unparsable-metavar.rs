// Issue #167477: metavar expansion parsing used to returns `None` for
//  both absence and error, leading to ICEs via unwraps assuming one was present.

macro_rules! makro {
    ($m:meta) => {
        #[cfg($m)]
        const _: () = ();
    }
}

#[cfg(f(_))]
//~^ ERROR: expected identifier, found reserved identifier `_`
//~| ERROR: malformed `cfg` attribute input
const _EXPANDED: () = ();

fn main() {
    makro!(f(_));
    //~^ ERROR: expected a literal (`1u8`, `1.0f32`, `"string"`, etc.) here, found expression
}
