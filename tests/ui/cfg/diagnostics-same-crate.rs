//@ compile-flags: --cfg 'feature="what"
#![allow(unexpected_cfgs)] // since we want to recognize them as unexpected

pub mod inner {
    #[cfg(false)] //~ NOTE the item is gated here
    pub fn uwu() {}
    //~^ NOTE found an item that was configured out

    #[cfg(false)] //~ NOTE the item is gated here
    //~^ NOTE the item is gated here
    //~| NOTE the item is gated here
    pub mod doesnt_exist {
        //~^ NOTE found an item that was configured out
        //~| NOTE found an item that was configured out
        //~| NOTE found an item that was configured out
        pub fn hello() {}
        pub mod hi {}
    }

    cfg_select! {
        false => { //~ NOTE the item is gated here
            //~^ NOTE the item is gated here
            //~| NOTE the item is gated here
            pub mod selected_out {
                //~^ NOTE found an item that was configured out
                //~| NOTE found an item that was configured out
                //~| NOTE found an item that was configured out
                pub fn hello() {}
                pub mod hi {}
            }
        }
        _ => {}
    }

    pub mod wrong {
        #[cfg(feature = "suggesting me fails the test!!")]
        pub fn meow() {}
    }

    pub mod right {
        #[cfg(feature = "what-a-cool-feature")] //~ NOTE the item is gated behind the `what-a-cool-feature` feature
        pub fn meow() {}
        //~^ NOTE found an item that was configured out
    }
}

mod placeholder {
    use super::inner::doesnt_exist;
    //~^ ERROR unresolved import `super::inner::doesnt_exist`
    //~| NOTE no `doesnt_exist` in `inner`
    use super::inner::doesnt_exist::hi;
    //~^ ERROR unresolved import `super::inner::doesnt_exist`
    //~| NOTE could not find `doesnt_exist` in `inner`
    use super::inner::selected_out;
    //~^ ERROR unresolved import `super::inner::selected_out`
    //~| NOTE no `selected_out` in `inner`
    use super::inner::selected_out::hi;
    //~^ ERROR unresolved import `super::inner::selected_out`
    //~| NOTE could not find `selected_out` in `inner`
}

#[cfg(i_dont_exist_and_you_can_do_nothing_about_it)] //~ NOTE the item is gated here
pub fn vanished() {} //~ NOTE found an item that was configured out

#[cfg(all(
    feature = "what",
    feature = "a", //~ NOTE the item is gated behind the `a` feature
))]
pub fn one_missing() {} //~ NOTE found an item that was configured out

#[cfg(all( //~ NOTE the item is gated behind multiple features
    feature = "what",
    feature = "a", //~ NOTE the item is gated behind the `a` feature
    feature = "cool", //~ NOTE the item is gated behind the `cool` feature
    feature = "feature", //~ NOTE the item is gated behind the `feature` feature
))]
pub fn many_missing() {} //~ NOTE found an item that was configured out

#[cfg(any( //~ NOTE the item is gated behind multiple features
    feature = "a", //~ NOTE the item is gated behind the `a` feature
    feature = "cool", //~ NOTE the item is gated behind the `cool` feature
))]
pub fn any_missing() {} //~ NOTE found an item that was configured out

fn main() {
    // There is no uwu at this path - no diagnostic.
    uwu(); //~ ERROR cannot find function
    //~^ NOTE not found in this scope

    // It does exist here - diagnostic.
    inner::uwu(); //~ ERROR cannot find function
    //~| NOTE not found in `inner`

    // The module isn't found - we get a diagnostic.
    inner::doesnt_exist::hello(); //~ ERROR cannot find
    //~| NOTE could not find `doesnt_exist` in `inner`

    // The module isn't found - we get a diagnostic.
    inner::selected_out::hello(); //~ ERROR cannot find
    //~| NOTE could not find `selected_out` in `inner`

    // It should find the one in the right module, not the wrong one.
    inner::right::meow(); //~ ERROR cannot find function
    //~| NOTE not found in `inner::right

    // Exists in the crate root - we show a diagnostic because we treat "no module DefId" as "crate
    // root DefId".
    vanished(); //~ ERROR cannot find function
    //~^ NOTE not found in this scope

    one_missing(); //~ ERROR cannot find function
    //~^ NOTE not found in this scope
    many_missing(); //~ ERROR cannot find function
    //~^ NOTE not found in this scope
    any_missing(); //~ ERROR cannot find function
    //~^ NOTE not found in this scope
}
