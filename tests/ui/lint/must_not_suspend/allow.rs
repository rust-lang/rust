//@ edition:2024
#![feature(must_not_suspend)]
#![deny(must_not_suspend)]

#[must_not_suspend]
struct No;

async fn shushspend() {}

pub async fn allow_one_but_not_another() {
    #[allow(must_not_suspend)]
    let g1 = No;
    let g2 = No;
    //~^ ERROR `No` held across

    shushspend().await;
    drop((g1, g2));
}

pub async fn expect_works() {
    #[expect(must_not_suspend)]
    let g1 = No;
    #[expect(must_not_suspend)]
    let g2 = No;

    shushspend().await;
    drop((g1, g2));
}

fn main() {
}
