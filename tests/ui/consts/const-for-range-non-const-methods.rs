#![feature(const_trait_impl, const_iter, iter_advance_by)]

const _: () = {
    let _ = (0..5).nth(2);
    //~^ ERROR cannot call non-const method
    let _ = (0..5).advance_by(2);
    //~^ ERROR cannot call non-const method
    let _ = (0..5).nth_back(2);
    //~^ ERROR cannot call non-const method
    let _ = (0..5).advance_back_by(2);
    //~^ ERROR cannot call non-const method
    let _ = (0..=5).nth(2);
    //~^ ERROR cannot call non-const method
    let _ = (0..=5).nth_back(2);
    //~^ ERROR cannot call non-const method
    let _ = (0..).nth(2);
    //~^ ERROR cannot call non-const method
};

fn main() {}
