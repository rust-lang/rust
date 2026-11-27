extern crate path_probe;

pub fn probe(values: &[u64], index: usize) -> u64 {
    path_probe::get(values, index)
}
