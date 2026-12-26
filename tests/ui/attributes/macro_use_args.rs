#[macro_use(ferris)] //~ERROR `macro_use` on modules does not accept any arguments
mod x {}

#[macro_use]
#[macro_use(corro)]
//~^ WARN duplicate `macro_use` attributes
//~| WARN `macro_use` on modules does not accept any arguments
mod y {}

fn main(){}
