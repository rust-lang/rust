use rustc_data_structures::owned_slice::OwnedSlice;
use rustc_hir::def_path_hash_map::{Config as HashMapConfig, DefPathHashMap};
use rustc_hir::definitions::DefPathToIndexMap;
use rustc_serialize::{Decodable, Decoder, Encodable, Encoder};
use rustc_span::def_id::{DefIndex, DefPathHash};

use crate::rmeta::EncodeContext;
use crate::rmeta::decoder::BlobDecodeContext;

pub(crate) enum DefPathHashMapRef<'tcx> {
    OwnedFromMetadata(
        odht::HashTable<HashMapConfig, OwnedSlice>,
        odht::HashTable<HashMapConfig, OwnedSlice>,
    ),
    BorrowedFromTcx(&'tcx DefPathToIndexMap),
}

impl DefPathHashMapRef<'_> {
    #[inline]
    pub(crate) fn def_path_hash_to_def_index(
        &self,
        def_path_hash: &DefPathHash,
    ) -> Option<DefIndex> {
        match self {
            DefPathHashMapRef::OwnedFromMetadata(det_map, non_det_map) => {
                let hash = &def_path_hash.local_hash();
                det_map.get(hash).or_else(|| non_det_map.get(hash))
            }
            DefPathHashMapRef::BorrowedFromTcx(_) => {
                panic!("DefPathHashMap::BorrowedFromTcx variant only exists for serialization")
            }
        }
    }
}

impl<'tcx> Encodable<EncodeContext<'tcx>> for DefPathHashMapRef<'tcx> {
    fn encode(&self, e: &mut EncodeContext<'tcx>) {
        match *self {
            DefPathHashMapRef::BorrowedFromTcx(map) => {
                fn encode_table(e: &mut EncodeContext<'_>, map: &DefPathHashMap) {
                    let bytes = map.raw_bytes();
                    e.emit_usize(bytes.len());
                    e.emit_raw_bytes(bytes);
                }

                encode_table(e, &map.before_parallel_alloc);

                let mut non_det_map = DefPathHashMap::default();
                for (hash, id) in map.after_parallel_alloc.as_ref().unwrap().iter() {
                    non_det_map.insert(hash, &e.local_defs_remapping.map_index(id.local_def_index));
                }

                encode_table(e, &non_det_map);
            }
            DefPathHashMapRef::OwnedFromMetadata(..) => {
                panic!("DefPathHashMap::OwnedFromMetadata variant only exists for deserialization")
            }
        }
    }
}

impl<'a> Decodable<BlobDecodeContext<'a>> for DefPathHashMapRef<'static> {
    fn decode(d: &mut BlobDecodeContext<'a>) -> DefPathHashMapRef<'static> {
        fn decode_table(
            d: &mut BlobDecodeContext<'_>,
        ) -> odht::HashTable<HashMapConfig, OwnedSlice> {
            let len = d.read_usize();
            let pos = d.position();
            let o = d.blob().bytes().clone().slice(|blob| &blob[pos..pos + len]);

            // Although we already have the data we need via the `OwnedSlice`, we still need
            // to advance the `DecodeContext`'s position so it's in a valid state after
            // the method. We use `read_raw_bytes()` for that.
            let _ = d.read_raw_bytes(len);

            odht::HashTable::from_raw_bytes(o).unwrap_or_else(|e| {
                panic!("decode error: {e}");
            })
        }

        let det_map = decode_table(d);
        let non_det_map = decode_table(d);

        DefPathHashMapRef::OwnedFromMetadata(det_map, non_det_map)
    }
}
