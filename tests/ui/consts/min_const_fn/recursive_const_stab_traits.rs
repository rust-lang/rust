#![feature(staged_api, const_trait_impl, rustc_attrs)]
#![unstable(feature = "this_test", issue = "none")]

#[rustc_const_unstable(feature = "this_test", issue = "none")]
#[rustc_const_stable_indirect]
pub const trait TestTrait {
    // Default body of rustc_const_stable_indirect trait enforces indirect const stability.
    fn test_method(&self) {
        unstastablefn(); //~ERROR cannot use `#[feature(this_test)]`
    }
}

// Private trait without `rustc_const_unstable` is implicitly `rustc_const_stable_indirect`.
const trait TestTraitInternal {
    fn test_method_internal(&self) {
        unstastablefn(); //~ERROR cannot use `#[feature(this_test)]`
    }
}

// rustc_const_stable_indirect does not make sense here.
#[stable(feature = "stable", since = "1.0")]
#[rustc_const_stable(feature = "stable", since = "1.0")] //~ERROR does not make sense
#[rustc_const_stable_indirect]
pub const trait TestTraitStable {}

#[rustc_const_unstable(feature = "this_test", issue = "none")]
pub const trait TestTraitUnstable {
    fn test_method_unstable(&self);
}

// Impl of rustc_const_stable_indirect trait enforces indirect const stability.
#[rustc_const_unstable(feature = "this_test", issue = "none")]
const impl TestTrait for i32 {
    fn test_method(&self) {
        unstastablefn(); //~ERROR cannot use `#[feature(this_test)]`
    }
}
const impl TestTraitInternal for i32 {
    fn test_method_internal(&self) {
        unstastablefn(); //~ERROR cannot use `#[feature(this_test)]`
    }
}

#[rustc_const_unstable(feature = "this_test", issue = "none")]
const impl TestTraitUnstable for i32 {
    fn test_method_unstable(&self) {
        unstastablefn();
    }
}

// Stable const fn can only call methods from rustc_const_stable_indirect traits.
#[stable(feature = "stable", since = "1.0")]
#[rustc_const_stable(feature = "stable", since = "1.0")]
#[rustc_allow_const_fn_unstable(const_trait_impl)]
const fn stablefn() {
    i32::test_method(&0);
    i32::test_method_internal(&0);
    i32::test_method_unstable(&0); //~ERROR: cannot use `#[feature(this_test)]`
}

// Unstable const fn can call anything.
#[rustc_const_unstable(feature = "this_test", issue = "none")]
const fn unstastablefn() {
    i32::test_method(&0);
    i32::test_method_internal(&0);
    i32::test_method_unstable(&0);
}

fn main() {}
