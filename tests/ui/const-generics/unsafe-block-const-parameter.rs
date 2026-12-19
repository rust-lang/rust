fn func<const N: usize>(_x: [(); unsafe { N }]) {
    //~^ ERROR: generic parameters may not be used in const operations
}

fn main() {}
