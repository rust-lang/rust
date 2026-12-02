//@ revisions: current next
//@ ignore-compare-mode-next-solver (explicit revisions)
//@[next] compile-flags: -Znext-solver
//@ reference: attributes.diagnostic.do_not_recommend.intro

trait A {}

#[diagnostic::do_not_recommend(position = "message")]
impl<T1> A for (T1,) {}

#[diagnostic::do_not_recommend(position = "message")]
impl<T1, T2> A for (T1, T2) {}

#[diagnostic::do_not_recommend(position = "message")]
impl<T1, T2, T3> A for (T1, T2, T3) {}

impl A for i32 {}

fn check_a(a: impl A) {}

trait B {}

#[diagnostic::do_not_recommend(position = "suggestion")]
impl<T1> B for (T1,) {}

#[diagnostic::do_not_recommend(position = "suggestion")]
impl<T1, T2> B for (T1, T2) {}

#[diagnostic::do_not_recommend(position = "suggestion")]
impl<T1, T2, T3> B for (T1, T2, T3) {}

impl B for i32 {}

fn check_b(a: impl B) {}

trait C {}

#[diagnostic::do_not_recommend(position = "suggestion", position = "message")]
impl<T1> C for (T1,) {}

#[diagnostic::do_not_recommend(position = "suggestion", position = "message")]
impl<T1, T2> C for (T1, T2) {}

#[diagnostic::do_not_recommend(position = "suggestion", position = "message")]
impl<T1, T2, T3> C for (T1, T2, T3) {}

impl C for i32 {}

fn check_c(a: impl C) {}

trait D {}

#[diagnostic::do_not_recommend]
impl<T1> D for (T1,) {}

#[diagnostic::do_not_recommend]
impl<T1, T2> D for (T1, T2) {}

#[diagnostic::do_not_recommend]
impl<T1, T2, T3> D for (T1, T2, T3) {}

impl D for i32 {}

fn check_d(a: impl D) {}

trait E {}

#[diagnostic::do_not_recommend(position = "suggestion", position = "suggestion")]
impl<T1> E for (T1,) {}

#[diagnostic::do_not_recommend(position = "suggestion", position = "suggestion")]
impl<T1, T2> E for (T1, T2) {}

#[diagnostic::do_not_recommend(position = "suggestion", position = "suggestion")]
impl<T1, T2, T3> E for (T1, T2, T3) {}

impl E for i32 {}

fn check_e(a: impl E) {}

trait F {}

#[diagnostic::do_not_recommend(whatever = "foo", position = "suggestion")]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T1> F for (T1,) {}

#[diagnostic::do_not_recommend(whatever = "foo", position = "suggestion")]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T1, T2> F for (T1, T2) {}

#[diagnostic::do_not_recommend(whatever = "foo", position = "suggestion")]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T1, T2, T3> F for (T1, T2, T3) {}

impl F for i32 {}

fn check_f(a: impl F) {}

trait G {}

#[diagnostic::do_not_recommend(position = "message")]
#[diagnostic::do_not_recommend(position = "suggestion")]
impl<T1> G for (T1,) {}

#[diagnostic::do_not_recommend(position = "message")]
#[diagnostic::do_not_recommend(position = "suggestion")]
impl<T1, T2> G for (T1, T2) {}

#[diagnostic::do_not_recommend(position = "message")]
#[diagnostic::do_not_recommend(position = "suggestion")]
impl<T1, T2, T3> G for (T1, T2, T3) {}

impl G for i32 {}

fn check_g(a: impl G) {}

trait H {}

#[diagnostic::do_not_recommend(whatever, position = "suggestion")]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T1> H for (T1,) {}

#[diagnostic::do_not_recommend(whatever, position = "suggestion")]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T1, T2> H for (T1, T2) {}

#[diagnostic::do_not_recommend(whatever, position = "suggestion")]
//~^ WARNING malformed `#[diagnostic::do_not_recommend]` attribute
impl<T1, T2, T3> H for (T1, T2, T3) {}

impl H for i32 {}

fn check_h(a: impl H) {}

trait J {}

#[diagnostic::do_not_recommend(position = "suggestion")]
#[diagnostic::do_not_recommend(position = "message")]
impl<T1> J for (T1,) {}

#[diagnostic::do_not_recommend(position = "suggestion")]
#[diagnostic::do_not_recommend(position = "message")]
impl<T1, T2> J for (T1, T2) {}

#[diagnostic::do_not_recommend(position = "suggestion")]
#[diagnostic::do_not_recommend(position = "message")]
impl<T1, T2, T3> J for (T1, T2, T3) {}

impl J for i32 {}

fn check_j(a: impl J) {}

trait Control {}

impl<T1> Control for (T1,) {}

impl<T1, T2> Control for (T1, T2) {}

impl<T1, T2, T3> Control for (T1, T2, T3) {}

impl Control for i32 {}

fn check_control(a: impl Control) {}

fn main() {
    check_a(());
    //~^ ERROR the trait bound `(): A` is not satisfied
    check_b(());
    //~^ ERROR the trait bound `(): B` is not satisfied
    check_c(());
    //~^ ERROR the trait bound `(): C` is not satisfied
    check_d(());
    //~^ ERROR the trait bound `(): D` is not satisfied
    check_e(());
    //~^ ERROR the trait bound `(): E` is not satisfied
    check_f(());
    //~^ ERROR the trait bound `(): F` is not satisfied
    check_g(());
    //~^ ERROR the trait bound `(): G` is not satisfied
    check_h(());
    //~^ ERROR the trait bound `(): H` is not satisfied
    check_j(());
    //~^ ERROR the trait bound `(): J` is not satisfied
    check_control(());
    //~^ ERROR the trait bound `(): Control` is not satisfied
}
