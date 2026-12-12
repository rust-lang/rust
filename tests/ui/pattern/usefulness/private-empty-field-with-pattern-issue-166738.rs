mod module {
    enum Never {}
    pub struct Thing {
        // Note: private field
        field: (Never,),
    }
}

use module::Thing;

fn foo(x: Thing) {
    // Exhaustiveness refuses to observe the uninhabitedness of the private field, but that field
    // has a subpattern. This used to ICE; it's now just a delayed bug.
    let Thing { field: (y,) } = x;
    //~^ ERROR private
    //~| ERROR private
}

fn main() {}
