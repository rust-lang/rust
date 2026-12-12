fn main() {
    // const INPUT: &str = include_str!("input.txt");
    const INPUT: &str = r#"Hello
Hola
Bonjour
Ciao
"#;
    let parsed = parse(INPUT);

    let value = part1(&parsed);
    println!("Part 1: {value}");

    let value = part2(&parsed);
    println!("Part 2: {value}");

    let value = part3(&parsed);
    println!("Part 3: {value}");
}

struct Ferris {
//~^ HELP: consider annotating `Ferris` with `#[derive(Clone)]`
//~| HELP: consider annotating `Ferris` with `#[derive(Clone)]`
    greeting: String,
    count: usize,
}

impl Ferris {
    pub fn new(greeting: &str) -> Self {
        Ferris {
            greeting: greeting.to_string(),
            count: 0,
        }
    }

    pub fn greet(&mut self) {
        self.count += 1;
        println!("{}", self.greeting);
    }

    pub fn greet_count(&self) -> usize {
        self.count
    }
}

type ParsedData = Vec<Ferris>;

fn parse(input: &str) -> ParsedData {
    input.lines().map(Ferris::new).collect()
}

fn part1(data: &ParsedData) -> usize {
    let mut a = data.clone();
    //~^ NOTE: `Vec<Ferris>` doesn't implement `Clone`
    let mut crabs = a;
    for crab in crabs { //~ NOTE: this iterator yields `&` references
        crab.greet(); //~ ERROR: cannot borrow `*crab` as mutable
        //~^ NOTE: `crab` is a `&` reference
    }
    crabs.iter().map(Ferris::greet_count).sum()
}

fn part2(data: &ParsedData) -> usize {
    for crab in data.clone() { //~ NOTE: this iterator yields `&` references
        //~^ NOTE: `Vec<Ferris>` doesn't implement `Clone`
        crab.greet(); //~ ERROR: cannot borrow `*crab` as mutable
        //~^ NOTE: `crab` is a `&` reference
    }
    0
}

fn part3(_data: &ParsedData) -> usize {
    0
}
