//! This module contains some shared code for encoding and decoding various
//! things from the `ty` module, and in particular implements support for
//! "shorthands" which allow to have pointers back into the already encoded
//! stream instead of re-encoding the same thing twice.
//!
//! The functionality in here is shared between persisting to crate metadata and
//! persisting to incr. comp. caches.

use rustc_serialize::{Decodable, Encodable};

pub use self::ref_decodable::RefDecodable;
use crate::infer::canonical::{CanonicalVarKind, CanonicalVarKinds};
use crate::mir;
use crate::mir::interpret::{AllocId, ConstAllocation, CtfeProvenance};
use crate::ty::{self, AdtDef, AdtDefData, GenericArgs, Ty, TyCtxt};

mod ref_decodable;

use rustc_type_ir::EncodableWithShorthand;
pub use rustc_type_ir::{SHORTHAND_OFFSET, TyDecoder, TyEncoder};

#[allow(rustc::usage_of_ty_tykind)]
impl<'tcx, E: TyEncoder<Interner = TyCtxt<'tcx>>> EncodableWithShorthand<E> for Ty<'tcx> {
    type Variant = ty::TyKind<'tcx>;

    #[inline]
    fn variant(&self) -> Self::Variant {
        self.kind()
    }
}

impl<'tcx, E: TyEncoder<Interner = TyCtxt<'tcx>>> Encodable<E> for Ty<'tcx> {
    fn encode(&self, e: &mut E) {
        rustc_type_ir::encode_with_shorthand(e, self, TyEncoder::type_shorthands);
    }
}

impl<'tcx, E: TyEncoder<Interner = TyCtxt<'tcx>>> Encodable<E> for ty::Pattern<'tcx> {
    fn encode(&self, e: &mut E) {
        self.0.0.encode(e);
    }
}

impl<'tcx, E: TyEncoder<Interner = TyCtxt<'tcx>>> Encodable<E> for ty::ValTree<'tcx> {
    fn encode(&self, e: &mut E) {
        self.0.0.encode(e);
    }
}

impl<'tcx, E: TyEncoder<Interner = TyCtxt<'tcx>>> Encodable<E> for ConstAllocation<'tcx> {
    fn encode(&self, e: &mut E) {
        self.inner().encode(e)
    }
}

const ADT_DEF_ENCODED_INLINE: usize = 0;

impl<'tcx, E: TyEncoder<Interner = TyCtxt<'tcx>>> Encodable<E> for AdtDef<'tcx> {
    fn encode(&self, e: &mut E) {
        // Note: we could in theory use encode_with_shorthand here, but that is tailored towards
        // enums, and AdtDef is not an enum...
        let existing_shorthand = e.adt_def_shorthands().get(self).copied();
        if let Some(shorthand) = existing_shorthand {
            // We encode the ADT def with a shorthand
            e.emit_usize(shorthand);
            return;
        }

        // We encode the ADT def inline
        e.emit_usize(ADT_DEF_ENCODED_INLINE);

        let start = e.position();
        self.0.0.encode(e);

        const {
            assert!(SHORTHAND_OFFSET != ADT_DEF_ENCODED_INLINE);
        }

        let shorthand = start + SHORTHAND_OFFSET;
        e.adt_def_shorthands().insert(*self, shorthand);
    }
}

impl<'tcx, E: TyEncoder<Interner = TyCtxt<'tcx>>> Encodable<E> for AllocId {
    fn encode(&self, e: &mut E) {
        e.encode_alloc_id(self)
    }
}

impl<'tcx, E: TyEncoder<Interner = TyCtxt<'tcx>>> Encodable<E> for CtfeProvenance {
    fn encode(&self, e: &mut E) {
        self.into_parts().encode(e);
    }
}

impl<'tcx, E: TyEncoder<Interner = TyCtxt<'tcx>>> Encodable<E> for ty::ParamEnv<'tcx> {
    fn encode(&self, e: &mut E) {
        self.caller_bounds.encode(e);
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for Ty<'tcx> {
    #[allow(rustc::usage_of_ty_tykind)]
    fn decode(decoder: &mut D) -> Ty<'tcx> {
        // Handle shorthands first, if we have a usize > 0x80.
        if decoder.positioned_at_shorthand() {
            let pos = decoder.read_usize();
            assert!(pos >= SHORTHAND_OFFSET);
            let shorthand = pos - SHORTHAND_OFFSET;

            decoder.cached_ty_for_shorthand(shorthand, |decoder| {
                decoder.with_position(shorthand, Ty::decode)
            })
        } else {
            let tcx = decoder.interner();
            tcx.mk_ty_from_kind(ty::TyKind::decode(decoder))
        }
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for GenericArgs<'tcx> {
    fn decode(decoder: &mut D) -> Self {
        let len = decoder.read_usize();
        let tcx = decoder.interner();
        tcx.mk_args_from_iter(
            (0..len).map::<ty::GenericArg<'tcx>, _>(|_| Decodable::decode(decoder)),
        )
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for mir::Place<'tcx> {
    fn decode(decoder: &mut D) -> Self {
        let local: mir::Local = Decodable::decode(decoder);
        let len = decoder.read_usize();
        let projection = decoder.interner().mk_place_elems_from_iter(
            (0..len).map::<mir::PlaceElem<'tcx>, _>(|_| Decodable::decode(decoder)),
        );
        mir::Place { local, projection }
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for CanonicalVarKinds<'tcx> {
    fn decode(decoder: &mut D) -> Self {
        let len = decoder.read_usize();
        decoder.interner().mk_canonical_var_infos_from_iter(
            (0..len).map::<CanonicalVarKind<'tcx>, _>(|_| Decodable::decode(decoder)),
        )
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for AllocId {
    fn decode(decoder: &mut D) -> Self {
        decoder.decode_alloc_id()
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for CtfeProvenance {
    fn decode(decoder: &mut D) -> Self {
        let parts = Decodable::decode(decoder);
        CtfeProvenance::from_parts(parts)
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for ty::SymbolName<'tcx> {
    fn decode(decoder: &mut D) -> Self {
        ty::SymbolName::new(decoder.interner(), decoder.read_str())
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for ty::ParamEnv<'tcx> {
    fn decode(d: &mut D) -> Self {
        let caller_bounds = Decodable::decode(d);
        ty::ParamEnv { caller_bounds }
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for ty::Pattern<'tcx> {
    fn decode(decoder: &mut D) -> Self {
        decoder.interner().mk_pat(Decodable::decode(decoder))
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for ty::ValTree<'tcx> {
    fn decode(decoder: &mut D) -> Self {
        decoder.interner().intern_valtree(Decodable::decode(decoder))
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for ConstAllocation<'tcx> {
    fn decode(decoder: &mut D) -> Self {
        decoder.interner().mk_const_alloc(Decodable::decode(decoder))
    }
}

impl<'tcx, D: TyDecoder<Interner = TyCtxt<'tcx>>> Decodable<D> for AdtDef<'tcx> {
    fn decode(decoder: &mut D) -> Self {
        let marker = decoder.read_usize();
        let data = if marker == ADT_DEF_ENCODED_INLINE {
            // The AdtDef is stored inline; decode it directly
            Decodable::decode(decoder)
        } else {
            assert!(marker >= SHORTHAND_OFFSET);
            let shorthand = marker - SHORTHAND_OFFSET;

            decoder.with_position(shorthand, AdtDefData::decode)
        };
        decoder.interner().mk_adt_def_from_data(data)
    }
}

/// Declares implementations of all [`Decoder`](rustc_serialize::Decoder) methods,
/// each of which forwards to a method of the same name on some underlying decoder,
/// typically a field of type [`MemDecoder`](rustc_serialize::opaque::MemDecoder).
///
/// Call this macro within an impl block `impl Decoder for $MyDecoder { ... }`.
pub macro forward_all_decoder_methods_to {
    (
        // Make the caller provide an explicit `self` (using closure syntax),
        // so that `$inner:expr` can refer to `self` without violating hygiene.
        //
        // This isn't an actual closure, because it needs to work for both
        // `&self` and `&mut self` methods.
        |$self:ident| $inner:expr
    ) => {
        #[inline] fn read_usize(&mut $self) -> usize { $inner.read_usize() }
        #[inline] fn read_u128 (&mut $self) -> u128  { $inner.read_u128()  }
        #[inline] fn read_u64  (&mut $self) -> u64   { $inner.read_u64()   }
        #[inline] fn read_u32  (&mut $self) -> u32   { $inner.read_u32()   }
        #[inline] fn read_u16  (&mut $self) -> u16   { $inner.read_u16()   }
        #[inline] fn read_u8   (&mut $self) -> u8    { $inner.read_u8()    }
        #[inline] fn read_isize(&mut $self) -> isize { $inner.read_isize() }
        #[inline] fn read_i128 (&mut $self) -> i128  { $inner.read_i128()  }
        #[inline] fn read_i64  (&mut $self) -> i64   { $inner.read_i64()   }
        #[inline] fn read_i32  (&mut $self) -> i32   { $inner.read_i32()   }
        #[inline] fn read_i16  (&mut $self) -> i16   { $inner.read_i16()   }

        #[inline]
        fn read_raw_bytes(&mut $self, len: usize) -> &[u8] {
            $inner.read_raw_bytes(len)
        }

        #[inline]
        fn peek_byte(&$self) -> u8 {
            $inner.peek_byte()
        }

        #[inline]
        fn position(&$self) -> usize {
            $inner.position()
        }
    }
}
