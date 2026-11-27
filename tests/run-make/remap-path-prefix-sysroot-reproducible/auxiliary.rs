#[inline(never)]
pub fn get<T: Copy>(values: &[T], index: usize) -> T {
    values[index]
}

pub struct Worker;

impl Worker {
    pub fn consume(self) {}
}
