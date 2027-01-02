//@ edition: 2021
//@ check-pass

#![recursion_limit = "8"]
#![deny(if_let_rescope)]

type Layer<T, const N: usize> = [Vec<T>; N];
type Three<T, const N: usize> = Layer<Layer<Layer<T, N>, N>, N>;
type Six<T, const N: usize> = Three<Three<T, N>, N>;

fn make<T>() -> T {
    todo!()
}

pub fn check<const N: usize>() {
    make::<Layer<Six<String, N>, N>>();
    make::<Layer<Six<String, 1>, 1>>();
    if let Some(_) = None::<Six<String, N>> {} else {}
}

fn main() {}
