// Regression test for #66630.
//@ compile-flags: -Znext-solver=globally
use std::sync::Mutex;
use std::cell::RefCell;
use std::borrow::Borrow;

struct A {
    child: Mutex<RefCell<i32>>,
}

impl A {
    fn is_good(&self) -> bool {
        let cell = self.child.lock().unwrap();
        let opt_target = cell.borrow();
        //~^ NOTE: this method is `std::borrow::Borrow::borrow`
        //~| NOTE: this method is `std::borrow::Borrow::borrow`
        let _ = opt_target.abs(); //~ ERROR: no method named `abs` found for
        //~^ NOTE: method not found in `&std::sync::MutexGuard<'_, RefCell<i32>>`
        //~| NOTE: this returns `&std::sync::MutexGuard<'_, RefCell<i32>>`
        //~| NOTE: you might have meant to call `std::cell::RefCell::<T>::borrow` instead
        let _ = *opt_target > 1; //~ ERROR: no implementation for `std::sync::MutexGuard
        //~^ NOTE: std::sync::MutexGuard<'_, RefCell<i32>>
        //~| NOTE: `std::sync::MutexGuard<'_, RefCell<i32>>` does not implement `PartialOrd<{integer}>`
        //~| NOTE: this returns `std::sync::MutexGuard<'_, RefCell<i32>>`
        //~| NOTE: you might have meant to call `std::cell::RefCell::<T>::borrow` instead
        //~| NOTE: {integer}
        // Regression check for #167483.
        let _ = *opt_target > (loop {}); //~ ERROR: no implementation for `std::sync::MutexGuard<'_
        //~^ NOTE: _
        //~| NOTE: _
        //~| NOTE: std::sync::MutexGuard<'_, RefCell<i32>>
        1 < *opt_target //~ ERROR: E0277
        //~^ NOTE: no implementation for `{integer} < std::sync::MutexGuard<'_, RefCell<i32>>`
    }
}

struct Thing; //~ NOTE: an implementation of `Mul<_>` might be missing
//~^ NOTE: must implement `Mul<_>`

impl Thing {
    fn foo(self) -> Thing { self }
}

trait Trait {
    fn foo(self);
}

impl Trait for Thing {
    fn foo(self) {}
}

fn main() {
    // Regression check for #167499.
    let _ = Thing.foo() * 1u32.into(); //~ ERROR: cannot multiply `Thing` by `_`
    //~^ NOTE: Thing
    //~| NOTE: the trait `Mul` must be implemented
    //~| NOTE: _
}
