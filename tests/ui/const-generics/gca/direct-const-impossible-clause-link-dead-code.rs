//@ build-pass
//@ compile-flags: -Znext-solver -Clink-dead-code=true
#![feature(generic_const_items)]
#![feature(gca_min_const_items)]
#![feature(gca_const_items)]

const _BAD: () = core::gca!(<() as Unimplemented>::CT)
where
    for<'_delay> (): Unimplemented;

trait Unimplemented {
    const CT: ();
}

fn main() {}
