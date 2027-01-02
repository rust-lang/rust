extern crate answer;
extern crate extra;

fn main() {
    assert_eq!(unsafe { answer::answer() + extra::extra() }, 49);
}
