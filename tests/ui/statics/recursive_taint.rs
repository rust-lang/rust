//! regression test for #157197

static C: &'static usize = &(0 | E);
static E: usize = E;
//~^ ERROR: encountered static that tried to access itself during initialization

fn main() {}
