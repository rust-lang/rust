#[macro_use(ferris)] //~ERROR arguments to `macro_use` are not allowed here
mod x {}

#[macro_use]
#[macro_use(corro)] //~WARN duplicate `macro_use` attributes
mod y {}

fn main(){}
