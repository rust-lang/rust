//@ compile-flags: -Znext-solver

// Regression test for <https://github.com/rust-lang/rust/issues/167485>

trait Trait {
    type Gat<'lt>;
}

fn dyn_hoops<T: Trait>(_: T) -> *const dyn FnOnce(T::Gat<'_>) {
    loop {}
}

fn main() {
    let mut x = &mut &Some(&2);
    let force_fn_once = dyn_hoops::<u8>(0);
    //~^ ERROR: the trait bound `u8: Trait` is not satisfied
    //~| ERROR: the trait bound `u8: Trait` is not satisfied
    //~| ERROR: the trait bound `u8: Trait` is not satisfied
    match **x {
        Some(&_)
            if {
                (|| {
                    *x = &None;
                    drop(force_fn_once);
                    //~^ ERROR: the trait bound `u8: Trait` is not satisfied
                    //~| ERROR: the trait bound `u8: Trait` is not satisfied
                })();
                false
            } => {}
        _ => todo!(),
    }
}
