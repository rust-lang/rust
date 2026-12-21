//@ edition: 2021
//@ check-pass

#![deny(if_let_rescope, unfulfilled_lint_expectations)]
#![warn(unused_must_use)]

struct NoDrop;

#[must_use]
fn make<T, const N: usize>() -> [T; N] {
    todo!()
}

pub fn check<const N: usize>() {
    if let Some(_) = None::<[NoDrop; N]> {
    } else {
    }
    make::<String, N>();
    //~^ WARN unused return value of `make` that must be used
    make::<Guard, N>();
    //~^ WARN unused return value of `make` that must be used
}

struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {}
}

#[expect(if_let_rescope)]
pub fn significant<const N: usize>() {
    if let Some(_) = None::<[Guard; N]> {
    } else {
    }
}

#[expect(if_let_rescope)]
pub fn unknown<T, const N: usize>() {
    if let Some(_) = None::<[T; N]> {} else {}
}

pub fn nested<const N: usize, const M: usize>() {
    if let Some(_) = None::<[[String; N]; M]> {} else {}
    if let Some(_) = None::<[[Guard; 0]; M]> {} else {}
}

fn main() {}

pub struct Node<const N: usize>(pub Vec<[Node<N>; N]>);

pub fn recursive<const N: usize>() {
    if let Some(_) = None::<Node<N>> {} else {}
    make::<Node<N>, N>();
    //~^ WARN unused return value of `make` that must be used
}

pub fn copy_array<T, const N: usize>()
where
    [T; N]: Copy,
{
    if let Some(_) = None::<[T; N]> {} else {}
    if let Some(_) = None::<Vec<[T; N]>> {} else {}
}

#[expect(if_let_rescope)]
pub fn unrelated<T, U, const N: usize>()
where
    [T; N]: Copy,
{
    if let Some(_) = None::<Vec<[U; N]>> {} else {}
}
