use rustc_serialize::{Decodable, Decoder, Encodable, Encoder};

use crate::inherent::*;
use crate::predicates::{Clause, Predicate};
use crate::visit::TypeVisitable;
use crate::{self as ty, Const, ConstKind, Interner, Region, RegionKind, UnsafeBinderInner};

pub trait TyEncoder: rustc_span::SpanEncoder {
    type Interner: Interner;

    const CLEAR_CROSS_CRATE: bool;

    fn position(&self) -> usize;

    fn type_shorthands(
        &mut self,
    ) -> &mut rustc_data_structures::fx::FxHashMap<<Self::Interner as Interner>::Ty, usize>;

    fn predicate_shorthands(
        &mut self,
    ) -> &mut rustc_data_structures::fx::FxHashMap<ty::PredicateKind<Self::Interner>, usize>;

    /// Encodes a reference to an entry of a separate type table. Returns `false` if the encoder
    /// has no such table; the type is then encoded inline or as a shorthand.
    #[inline]
    fn encode_type_ref(&mut self, _: <Self::Interner as Interner>::Ty) -> bool {
        false
    }

    /// Like `encode_type_ref`, for predicates.
    #[inline]
    fn encode_predicate_ref(&mut self, _: ty::PredicateKind<Self::Interner>) -> bool {
        false
    }

    fn encode_alloc_id(&mut self, alloc_id: &<Self::Interner as Interner>::AllocId);
}

/// A decoder that can reconstruct interned type IR values by supplying the
/// interner that owns the decoded data.
///
/// Some serialized type IR wrappers only store their structural kind. When
/// decoding, those kinds have to be re-interned instead of rebuilt as raw
/// values, so their `Decodable` impls need access to the active interner in
/// addition to the byte stream.
pub trait InternerDecoder: Decoder {
    type Interner: Interner;

    fn interner(&self) -> Self::Interner;
}

pub trait TyDecoder: rustc_span::SpanDecoder + InternerDecoder {
    const CLEAR_CROSS_CRATE: bool;

    fn cached_ty_for_shorthand<F>(
        &mut self,
        shorthand: usize,
        or_insert_with: F,
    ) -> <Self::Interner as Interner>::Ty
    where
        F: FnOnce(&mut Self) -> <Self::Interner as Interner>::Ty;

    fn with_position<F, R>(&mut self, pos: usize, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R;

    /// The counterpart of `TyEncoder::encode_type_ref`.
    #[inline]
    fn decode_type_ref(&mut self) -> Option<<Self::Interner as Interner>::Ty> {
        None
    }

    /// The counterpart of `TyEncoder::encode_predicate_ref`.
    #[inline]
    fn decode_predicate_ref(&mut self) -> Option<ty::PredicateKind<Self::Interner>> {
        None
    }

    fn positioned_at_shorthand(&self) -> bool {
        (self.peek_byte() & (SHORTHAND_OFFSET as u8)) != 0
    }

    fn decode_alloc_id(&mut self) -> <Self::Interner as Interner>::AllocId;

    /// Reads the index of an allocation for `AllocDecodingSession`.
    #[inline]
    fn read_alloc_index(&mut self) -> u32 {
        self.read_u32()
    }
}

macro_rules! impl_binder_encode_decode {
    ($($t:ty),+ $(,)?) => {
        $(
            impl<I: Interner, E: rustc_serialize::Encoder> rustc_serialize::Encodable<E> for ty::Binder<I, $t>
            where
                $t: rustc_serialize::Encodable<E>,
                I::BoundVarKinds: rustc_serialize::Encodable<E>,
            {
                fn encode(&self, e: &mut E) {
                    self.bound_vars().encode(e);
                    self.as_ref().skip_binder().encode(e);
                }
            }
            impl<I: Interner, D: rustc_serialize::Decoder> rustc_serialize::Decodable<D> for ty::Binder<I, $t>
            where
                $t: TypeVisitable<I> + rustc_serialize::Decodable<D>,
                I::BoundVarKinds: rustc_serialize::Decodable<D>,
            {
                fn decode(decoder: &mut D) -> Self {
                    let bound_vars = rustc_serialize::Decodable::decode(decoder);
                    ty::Binder::bind_with_vars(rustc_serialize::Decodable::decode(decoder), bound_vars)
                }
            }
        )*
    }
}

impl_binder_encode_decode! {
    ty::FnSig<I>,
    ty::FnSigTys<I>,
    ty::TraitClause<I>,
    ty::ExistentialPredicate<I>,
    ty::TraitRef<I>,
    ty::ExistentialTraitRef<I>,
    ty::HostEffectClause<I>,
}

impl<T: GenericArgs<I>, I: Interner<GenericArgs = T>, E: Encoder> Encodable<E> for ty::Binder<I, T>
where
    T: Encodable<E>,
    I::BoundVarKinds: Encodable<E>,
{
    fn encode(&self, e: &mut E) {
        self.bound_vars().encode(e);
        self.as_ref().skip_binder().encode(e);
    }
}

impl<T: GenericArgs<I>, I: Interner<GenericArgs = T>, D: Decoder> Decodable<D> for ty::Binder<I, T>
where
    T: TypeVisitable<I> + Decodable<D>,
    I::BoundVarKinds: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        let bound_vars = Decodable::decode(decoder);
        ty::Binder::bind_with_vars(Decodable::decode(decoder), bound_vars)
    }
}

impl<I: Interner, E: Encoder> Encodable<E> for UnsafeBinderInner<I>
where
    I::Ty: Encodable<E>,
    I::BoundVarKinds: Encodable<E>,
{
    fn encode(&self, e: &mut E) {
        self.bound_vars().encode(e);
        self.as_ref().skip_binder().encode(e);
    }
}

impl<I: Interner, D: Decoder> Decodable<D> for UnsafeBinderInner<I>
where
    I::Ty: TypeVisitable<I> + Decodable<D>,
    I::BoundVarKinds: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        let bound_vars = Decodable::decode(decoder);
        ty::Binder::bind_with_vars(Decodable::decode(decoder), bound_vars).into()
    }
}

impl<I: Interner, E: Encoder> Encodable<E> for Region<I>
where
    RegionKind<I>: Encodable<E>,
{
    fn encode(&self, e: &mut E) {
        self.kind().encode(e);
    }
}

// Decoding a region needs an interner so it can decode a RegionKind and
// re-intern it.
impl<I: Interner, D: InternerDecoder<Interner = I>> Decodable<D> for Region<I>
where
    RegionKind<I>: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        decoder.interner().intern_region(Decodable::decode(decoder))
    }
}

impl<I: Interner, E: Encoder> Encodable<E> for Const<I>
where
    ConstKind<I>: Encodable<E>,
{
    fn encode(&self, e: &mut E) {
        self.kind().encode(e);
    }
}

impl<I: Interner, D: InternerDecoder<Interner = I>> Decodable<D> for Const<I>
where
    ConstKind<I>: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        Const::new(decoder.interner(), Decodable::decode(decoder))
    }
}

impl<I: Interner, E: TyEncoder<Interner = I>> Encodable<E> for Predicate<I>
where
    I::BoundVarKinds: Encodable<E>,
    ty::PredicateKind<I>: Encodable<E>,
{
    fn encode(&self, encoder: &mut E) {
        let kind = self.kind();
        kind.bound_vars().encode(encoder);
        if !encoder.encode_predicate_ref(kind.skip_binder()) {
            I::encode_with_shorthand(encoder, &kind.skip_binder(), TyEncoder::predicate_shorthands);
        }
    }
}

impl<I: Interner, D: TyDecoder<Interner = I>> Decodable<D> for Predicate<I>
where
    I::BoundVarKinds: Decodable<D>,
    ty::PredicateKind<I>: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        let bound_vars = Decodable::decode(decoder);
        // Bound vars are encoded separately from the predicate kind,
        // which may be a shorthand.
        let predicate_kind = ty::Binder::bind_with_vars(
            if let Some(kind) = decoder.decode_predicate_ref() {
                kind
            } else if decoder.positioned_at_shorthand() {
                let pos = decoder.read_usize();
                assert!(pos >= SHORTHAND_OFFSET);
                let shorthand = pos - SHORTHAND_OFFSET;

                decoder.with_position(shorthand, <ty::PredicateKind<I> as Decodable<D>>::decode)
            } else {
                <ty::PredicateKind<I> as Decodable<D>>::decode(decoder)
            },
            bound_vars,
        );
        Predicate::new(decoder.interner(), predicate_kind)
    }
}

impl<I: Interner, E: TyEncoder<Interner = I>> Encodable<E> for Clause<I>
where
    I::BoundVarKinds: Encodable<E>,
    ty::PredicateKind<I>: Encodable<E>,
{
    fn encode(&self, encoder: &mut E) {
        self.as_predicate().encode(encoder);
    }
}

impl<I: Interner, D: TyDecoder<Interner = I>> Decodable<D> for Clause<I>
where
    I::BoundVarKinds: Decodable<D>,
    ty::PredicateKind<I>: Decodable<D>,
{
    fn decode(decoder: &mut D) -> Self {
        Predicate::decode(decoder).expect_clause()
    }
}

/// The shorthand encoding uses an enum's variant index `usize`
/// and is offset by this value so it never matches a real variant.
/// This offset is also chosen so that the first byte is never < 0x80.
pub const SHORTHAND_OFFSET: usize = 0x80;

pub trait EncodableWithShorthand<E: TyEncoder>: Copy + Eq + std::hash::Hash {
    type Variant: Encodable<E>;
    fn variant(&self) -> Self::Variant;
}

impl<I: Interner, E: TyEncoder<Interner = I>> EncodableWithShorthand<E> for ty::PredicateKind<I>
where
    ty::PredicateKind<I>: Encodable<E>,
{
    type Variant = Self;

    #[inline]
    fn variant(&self) -> Self::Variant {
        *self
    }
}

/// Encode the given value or a previously cached shorthand.
///
/// Use `Interner::encode_with_shorthand` in generic code.
pub fn encode_with_shorthand<E, T, M>(encoder: &mut E, value: &T, cache: M)
where
    E: TyEncoder,
    M: for<'b> Fn(&'b mut E) -> &'b mut rustc_data_structures::fx::FxHashMap<T, usize>,
    T: EncodableWithShorthand<E>,
    // The discriminant and shorthand must have the same size.
    T::Variant: std::marker::DiscriminantKind<Discriminant = isize>,
{
    let existing_shorthand = cache(encoder).get(value).copied();
    if let Some(shorthand) = existing_shorthand {
        encoder.emit_usize(shorthand);
        return;
    }

    let variant = value.variant();

    let start = encoder.position();
    variant.encode(encoder);
    let len = encoder.position() - start;

    // The shorthand encoding uses the same usize as the
    // discriminant, with an offset so they can't conflict.
    let discriminant = std::intrinsics::discriminant_value(&variant);
    assert!(SHORTHAND_OFFSET > discriminant as usize);

    let shorthand = start + SHORTHAND_OFFSET;

    // Get the number of bits that leb128 could fit
    // in the same space as the fully encoded type.
    let leb128_bits = len * 7;

    // Check that the shorthand is a not longer than the
    // full encoding itself, i.e., it's an obvious win.
    if leb128_bits >= 64 || (shorthand as u64) < (1 << leb128_bits) {
        cache(encoder).insert(*value, shorthand);
    }
}
