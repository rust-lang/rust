//@ aux-build:stability_attribute_issue.rs
#![deny(deprecated)]

extern crate stability_attribute_issue;
use stability_attribute_issue::*;

fn main() {
    unstable();
    //~^ ERROR: use of unstable library feature `unstable_test_feature`
    //~| NOTE: see issue
    //~| NOTE: marked as unstable here
    //~| NOTE: this compiler was built
    unstable_msg();
    //~^ ERROR: use of unstable library feature `unstable_test_feature`
    //~| NOTE: message
    //~| NOTE: see issue
    //~| NOTE: marked as unstable here
    //~| NOTE: this compiler was built
}
