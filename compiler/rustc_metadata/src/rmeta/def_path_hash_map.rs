use rustc_data_structures::owned_slice::OwnedSlice;
use rustc_hir::def_path_hash_map::{Config as HashMapConfig, DefPathHashMap};
use rustc_hir::definitions::DefPathToIndexMap;
use rustc_serialize::{Decodable, Decoder, Encodable, Encoder};
use rustc_span::def_id::{DefIndex, DefPathHash};

use crate::rmeta::EncodeContext;
use crate::rmeta::decoder::BlobDecodeContext;

pub(crate) enum DefPathHashMapRef<'tcx> {
    OwnedFromMetadata(odht::HashTable<HashMapConfig, OwnedSlice>),
    BorrowedFromTcx(&'tcx DefPathToIndexMap),
}

impl DefPathHashMapRef<'_> {
    #[inline]
    pub(crate) fn def_path_hash_to_def_index(
        &self,
        def_path_hash: &DefPathHash,
    ) -> Option<DefIndex> {
        match self {
            DefPathHashMapRef::OwnedFromMetadata(map) => map.get(&def_path_hash.local_hash()),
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
                let mut new_map = unsafe {
                    // SAFETY: we reuse bytes from another `DefPathHashMap`, the other map is
                    // well-formed at the moment, so creation of this new map must succeed.
                    DefPathHashMap::from_raw_bytes_unchecked(map.before_parallel_alloc.raw_bytes())
                };

                #[allow(rustc::potential_query_instability)]
                let mut non_det_ids = map
                    .after_parallel_alloc
                    .as_ref()
                    .expect("must be set before metadata encoding")
                    .iter()
                    .collect::<Vec<_>>();

                non_det_ids.sort_by_key(|(hash, _)| *hash);

                for (hash, id) in non_det_ids {
                    new_map.insert(hash, &e.local_defs_remapping.map_index(id.local_def_index));
                }

                let bytes = new_map.raw_bytes();
                e.emit_usize(bytes.len());
                e.emit_raw_bytes(bytes);
            }
            DefPathHashMapRef::OwnedFromMetadata(..) => {
                panic!("DefPathHashMap::OwnedFromMetadata variant only exists for deserialization")
            }
        }
    }
}

impl<'a> Decodable<BlobDecodeContext<'a>> for DefPathHashMapRef<'static> {
    fn decode(d: &mut BlobDecodeContext<'a>) -> DefPathHashMapRef<'static> {
        let len = d.read_usize();
        let pos = d.position();
        let o = d.blob().bytes().clone().slice(|blob| &blob[pos..pos + len]);

        // Although we already have the data we need via the `OwnedSlice`, we still need
        // to advance the `DecodeContext`'s position so it's in a valid state after
        // the method. We use `read_raw_bytes()` for that.
        let _ = d.read_raw_bytes(len);

        let map = odht::HashTable::from_raw_bytes(o).unwrap_or_else(|e| {
            panic!("decode error: {e}");
        });

        DefPathHashMapRef::OwnedFromMetadata(map)
    }
}
