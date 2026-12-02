//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver
//@ reference: attributes.diagnostic.do_not_recommend.intro

trait A {}

#[diagnostic::do_not_recommend(position = "message")]
impl<T> A for T where T: Send {}

fn needs_a<T: A>() {}
//~^ NOTE required by a bound in `needs_a`
//~| NOTE required by this bound in `needs_a`

trait B {}

#[diagnostic::do_not_recommend(position = "suggestion")]
impl<T> B for T where T: Send {}
//~^ NOTE: required for `*mut ()` to implement `B`
//~| NOTE: unsatisfied trait bound introduced here

fn needs_b<T: B>() {}
//~^ NOTE required by a bound in `needs_b`
//~| NOTE: required by this bound in `needs_b`

trait C {}

#[diagnostic::do_not_recommend(position = "message", position = "suggestion")]
impl<T> C for T where T: Send {}

fn needs_c<T: C>() {}
//~^ NOTE required by a bound in `needs_c`
//~| NOTE required by this bound in `needs_c`

trait D {}

#[diagnostic::do_not_recommend]
impl<T> D for T where T: Send {}

fn needs_d<T: D>() {}
//~^ NOTE required by a bound in `needs_d`
//~| NOTE required by this bound in `needs_d`

trait E {}

#[diagnostic::do_not_recommend(whatever = "bar", position = "message")]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
//~| NOTE: invalid option found here
//~| NOTE: `#[warn(malformed_diagnostic_attributes)]` (part of `#[warn(unknown_or_malformed_diagnostic_attributes)]`) on by default
impl<T> E for T where T: Send {}

fn needs_e<T: E>() {}
//~^ NOTE required by a bound in `needs_e`
//~| NOTE required by this bound in `needs_e`

trait F {}

#[diagnostic::do_not_recommend(position = "message", position = "message")]
impl<T> F for T where T: Send {}

fn needs_f<T: F>() {}
//~^ NOTE required by a bound in `needs_f`
//~| NOTE required by this bound in `needs_f`

trait G {}

#[diagnostic::do_not_recommend(position = "message", whatever)]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
//~| NOTE: invalid option found here
impl<T> G for T where T: Send {}

fn needs_g<T: G>() {}
//~^ NOTE required by a bound in `needs_g`
//~| NOTE required by this bound in `needs_g`

trait H {}

#[diagnostic::do_not_recommend(position = "suggestion")]
#[diagnostic::do_not_recommend(position = "message")]
impl<T> H for T where T: Send {}

fn needs_h<T: H>() {}
//~^ NOTE required by a bound in `needs_h`
//~| NOTE required by this bound in `needs_h`

trait J {}

#[diagnostic::do_not_recommend(position = "message")]
#[diagnostic::do_not_recommend(position = "suggestion")]
impl<T> J for T where T: Send {}

fn needs_j<T: J>() {}
//~^ NOTE required by a bound in `needs_j`
//~| NOTE required by this bound in `needs_j`

trait Control {}

impl<T> Control for T where T: Send {}
//~^ NOTE: required for `*mut ()` to implement `Control`
//~| NOTE: unsatisfied trait bound introduced here

fn needs_control<T: Control>() {}
//~^ NOTE required by a bound in `needs_control`
//~| NOTE: required by this bound in `needs_control`

fn main() {
    needs_a::<*mut ()>();
    //~^ ERROR the trait bound `*mut (): A` is not satisfied
    //~| NOTE the trait `A` is not implemented for `*mut ()`

    needs_b::<*mut ()>();
    //~^ ERROR: the trait bound `*mut (): B` is not satisfied
    //~| NOTE: the trait `Send` is not implemented for `*mut ()`

    needs_c::<*mut ()>();
    //~^ ERROR the trait bound `*mut (): C` is not satisfied
    //~| NOTE the trait `C` is not implemented for `*mut ()`

    needs_d::<*mut ()>();
    //~^ ERROR the trait bound `*mut (): D` is not satisfied
    //~| NOTE the trait `D` is not implemented for `*mut ()`

    needs_e::<*mut ()>();
    //~^ ERROR the trait bound `*mut (): E` is not satisfied
    //~| NOTE the trait `E` is not implemented for `*mut ()`

    needs_f::<*mut ()>();
    //~^ ERROR the trait bound `*mut (): F` is not satisfied
    //~| NOTE the trait `F` is not implemented for `*mut ()`

    needs_g::<*mut ()>();
    //~^ ERROR the trait bound `*mut (): G` is not satisfied
    //~| NOTE the trait `G` is not implemented for `*mut ()`

    needs_h::<*mut ()>();
    //~^ ERROR the trait bound `*mut (): H` is not satisfied
    //~| NOTE the trait `H` is not implemented for `*mut ()`

    needs_j::<*mut ()>();
    //~^ ERROR the trait bound `*mut (): J` is not satisfied
    //~| NOTE the trait `J` is not implemented for `*mut ()`

    needs_control::<*mut ()>();
    //~^ ERROR: the trait bound `*mut (): Control` is not satisfied
    //~| NOTE: the trait `Send` is not implemented for `*mut ()`
}
