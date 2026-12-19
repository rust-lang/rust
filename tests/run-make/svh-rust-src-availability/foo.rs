pub fn unimplemented_case() {
    unimplemented!("message");
}

pub fn todo_case() {
    todo!("message");
}

pub fn unreachable_case() {
    unreachable!("message");
}

pub fn generic_case<T>() {
    unimplemented!("message");
}

pub fn dbg_case(x: u32) -> u32 {
    dbg!(x)
}
