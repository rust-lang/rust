#[link(kind = "dylib")] extern "C" {} //~ ERROR E0459

fn main() {
}

//@ reference: items.extern.attributes.link.name-requirement
