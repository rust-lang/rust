use std::io::Cursor;

use super::*;

fn compress(data: &[u8]) -> Vec<u8> {
    let mut compressed = Vec::new();
    xz2::read::XzEncoder::new(data, 6).read_to_end(&mut compressed).unwrap();
    compressed
}

#[test]
fn test_varint_basic() {
    let (val, pos) = read_varint(&[0x00], 0).unwrap();
    assert_eq!(val, 0);
    assert_eq!(pos, 1);

    let (val, pos) = read_varint(&[0x01], 0).unwrap();
    assert_eq!(val, 1);
    assert_eq!(pos, 1);

    // 2000: groups 80, 15 -> 0xD0, 0x0F
    let (val, pos) = read_varint(&[0xD0, 0x0F], 0).unwrap();
    assert_eq!(val, 2000);
    assert_eq!(pos, 2);

    // 1000000: groups 64, 4, 61 -> 0xC0, 0x84, 0x3D
    let (val, pos) = read_varint(&[0xC0, 0x84, 0x3D], 0).unwrap();
    assert_eq!(val, 1000000);
    assert_eq!(pos, 3);
}

#[test]
fn test_varint_invalid() {
    // The last byte says that another one follows.
    assert!(read_varint(&[], 0).is_err());
    assert!(read_varint(&[0x80], 0).is_err());
    // Nine bytes is the longest a varint can be.
    assert!(read_varint(&[0xFF; 10], 0).is_err());
}

#[test]
fn test_empty_file() {
    let data = Cursor::new(Vec::new());
    assert!(uncompressed_size(data).is_err());
}

#[test]
fn test_too_small() {
    let data = Cursor::new(vec![0u8; 5]);
    assert!(uncompressed_size(data).is_err());
}

#[test]
fn test_not_xz() {
    let data = Cursor::new(vec![0u8; 100]);
    assert!(uncompressed_size(data).is_err());
}

#[test]
fn test_round_trip_single_block() {
    let data: Vec<u8> = (0..=255u8).collect();
    let size = uncompressed_size(Cursor::new(compress(&data))).unwrap();
    assert_eq!(size, data.len() as u64);
}

#[test]
fn test_round_trip_empty() {
    let size = uncompressed_size(Cursor::new(compress(&[]))).unwrap();
    assert_eq!(size, 0);
}

#[test]
fn test_round_trip_larger_file() {
    // A larger file needs more than one byte for each size in the index.
    let data: Vec<u8> = (0..1_000_000).map(|i| (i % 256) as u8).collect();
    let size = uncompressed_size(Cursor::new(compress(&data))).unwrap();
    assert_eq!(size, data.len() as u64);
}

#[test]
fn test_round_trip_multiple_blocks() {
    // The multi-threaded encoder starts a new block every `block_size` bytes,
    // so the index gets one record for each of them.
    let data: Vec<u8> = (0..1_000_000).map(|i| (i % 256) as u8).collect();
    let stream = xz2::stream::MtStreamBuilder::new()
        .threads(2)
        .block_size(64 * 1024)
        .preset(6)
        .encoder()
        .unwrap();
    let mut compressed = Vec::new();
    xz2::read::XzEncoder::new_stream(&data[..], stream).read_to_end(&mut compressed).unwrap();

    let size = uncompressed_size(Cursor::new(compressed)).unwrap();
    assert_eq!(size, data.len() as u64);
}

#[test]
fn test_multiple_streams() {
    let mut compressed = compress(&[0u8; 1000]);
    compressed.extend(compress(&[1u8; 1000]));
    assert!(uncompressed_size(Cursor::new(compressed)).is_err());
}

#[test]
fn test_stream_padding() {
    let mut compressed = compress(&[0u8; 1000]);
    compressed.extend([0u8; 4]);
    assert!(uncompressed_size(Cursor::new(compressed)).is_err());
}

#[test]
fn test_corrupt_index() {
    let mut compressed = compress(&[0u8; 1000]);
    // The byte right before the footer and the CRC32 of the index.
    let pos = compressed.len() - 12 - 4 - 1;
    compressed[pos] ^= 0xFF;
    assert!(uncompressed_size(Cursor::new(compressed)).is_err());
}
