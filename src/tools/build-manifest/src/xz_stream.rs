//! Parse the uncompressed size from an XZ stream.
//!
//! The XZ file format stores compressed blocks in a stream; each block's
//! uncompressed size lives in the index that precedes the 12-byte footer.
//! This module reads the footer, locates the index, and sums the uncompressed
//! sizes of all blocks, returning the total size of the decompressed data
//! (which matches the original tar file).

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

#[cfg(test)]
mod tests;

/// Size in bytes of the stream header.
const HEADER_SIZE: u64 = 12;
/// Size in bytes of the stream footer.
const FOOTER_SIZE: u64 = 12;
/// Size in bytes of the index of a stream without blocks, which is the smallest one.
const MIN_INDEX_SIZE: u64 = 8;

/// Read an XZ-compressed file and return the size of the data it decompresses to.
///
/// The file has to be a single stream. Several concatenated streams, or stream
/// padding after the footer, are an error.
pub(crate) fn uncompressed_size<R: Read + Seek>(mut reader: R) -> io::Result<u64> {
    let file_len = reader.seek(SeekFrom::End(0))?;

    if file_len < HEADER_SIZE + MIN_INDEX_SIZE + FOOTER_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "file too small for an XZ stream",
        ));
    }

    let mut footer = [0u8; FOOTER_SIZE as usize];
    reader.seek(SeekFrom::Start(file_len - FOOTER_SIZE))?;
    reader.read_exact(&mut footer)?;

    // The footer ends with the magic bytes 'Y' 'Z'.
    if footer[10] != 0x59 || footer[11] != 0x5a {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("not an XZ file: footer magic is {:02x}{:02x}", footer[10], footer[11]),
        ));
    }

    // Backward Size is bytes 4-7 (little-endian u32), and gives the size of the index.
    let backward_size = u32::from_le_bytes([footer[4], footer[5], footer[6], footer[7]]);
    let index_size = ((backward_size as u64) + 1) * 4;

    if index_size > file_len - HEADER_SIZE - FOOTER_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid XZ index size {index_size} (backward_size={backward_size})"),
        ));
    }

    // Index structure:
    //   [indicator: 1 byte]
    //   [record_count: varint]
    //   [records]*  -- each record: unpadded_size (varint), uncompressed_size (varint)
    //   [padding: 0-3 bytes]
    //   [CRC32: 4 bytes]
    let mut index = vec![0u8; index_size as usize];
    reader.seek(SeekFrom::Start(file_len - FOOTER_SIZE - index_size))?;
    reader.read_exact(&mut index)?;

    if index[0] != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected index indicator byte 0x{:02x}", index[0]),
        ));
    }

    // The last 4 bytes are the CRC32 of everything before them.
    let (index_data, index_crc) = index.split_at(index.len() - 4);
    let index_crc = u32::from_le_bytes(index_crc.try_into().unwrap());
    let mut crc = flate2::Crc::new();
    crc.update(index_data);
    if crc.sum() != index_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("index CRC mismatch: expected 0x{index_crc:08x}, got 0x{:08x}", crc.sum()),
        ));
    }

    // The record count comes right after the indicator byte.
    let (record_count, mut pos) = read_varint(index_data, 1)?;

    let mut blocks_size = 0u64;
    let mut uncompressed_total = 0u64;
    for _ in 0..record_count {
        let (unpadded_size, after_unpadded) = read_varint(index_data, pos)?;
        let (uncompressed_size, after_uncompressed) = read_varint(index_data, after_unpadded)?;
        pos = after_uncompressed;

        // A block is padded to a multiple of four bytes in the file.
        blocks_size = blocks_size.saturating_add(unpadded_size.saturating_add(3) & !3);
        uncompressed_total =
            uncompressed_total.checked_add(uncompressed_size).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "XZ uncompressed size overflows")
            })?;
    }

    // XZ stream layout:
    //   [stream header: 12 bytes]
    //   [blocks]
    //   [index]
    //   [stream footer: 12 bytes]
    // If this is not the whole file, there is another stream or stream padding
    // in front of the stream that was just read, and the total would be wrong.
    let stream_size = (HEADER_SIZE + index_size + FOOTER_SIZE).saturating_add(blocks_size);
    if stream_size != file_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("XZ stream is {stream_size} bytes, but the file is {file_len} bytes"),
        ));
    }

    Ok(uncompressed_total)
}

/// Parse the uncompressed size from an XZ file on disk.
pub(crate) fn uncompressed_size_from_path(path: &Path) -> io::Result<u64> {
    let file = File::open(path)?;
    uncompressed_size(file)
}

/// Read a LEB128-style varint (7 bits per byte, LSB first, high bit = more).
fn read_varint(data: &[u8], mut pos: usize) -> io::Result<(u64, usize)> {
    let mut result: u64 = 0;
    let mut shift = 0;

    while pos < data.len() {
        let byte = data[pos];
        pos += 1;

        result |= (byte as u64 & 0x7f) << shift;
        shift += 7;

        if shift > 63 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "varint overflow"));
        }

        if byte & 0x80 == 0 {
            return Ok((result, pos));
        }
    }

    Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated varint"))
}
