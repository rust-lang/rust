use std::io::{self, BufRead, BufReader, Read};

#[test]
fn chain_size_hint_saturates() {
    assert_eq!(io::repeat(0).chain(&[1u8][..]).bytes().size_hint(), (usize::MAX, None));
    assert_eq!((&[1u8][..]).chain(io::repeat(0)).bytes().size_hint(), (usize::MAX, None));
}

#[test]
fn bufreader_size_hint_saturates() {
    let mut reader = BufReader::new(io::repeat(0));
    let buffer = reader.fill_buf().unwrap();
    assert!(!buffer.is_empty());
    assert_eq!(reader.bytes().size_hint(), (usize::MAX, None));
}
