//@ revisions: no_feature specialization min_specialization

#![cfg_attr(specialization, feature(specialization))]
#![cfg_attr(min_specialization, feature(min_specialization, specialization))]
#![cfg_attr(any(specialization, min_specialization), feature(inherent_associated_types))]

struct S;

impl S {
    default type Assoc = ();
    //~^ ERROR `default` is only allowed on items in trait impls
    //[no_feature]~| ERROR specialization is experimental
    //[no_feature]~| ERROR inherent associated types are unstable
    default const VALUE: i32 = 42;
    //~^ ERROR `default` is only allowed on items in trait impls
    //[no_feature]~| ERROR specialization is experimental
    default fn f(&self) {}
    //~^ ERROR `default` is only allowed on items in trait impls
    //[no_feature]~| ERROR specialization is experimental
}

fn main() {}
