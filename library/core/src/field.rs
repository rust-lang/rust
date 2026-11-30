//! Field Reflection

use crate::hash::{Hash, Hasher};
use crate::marker::PhantomData;
use crate::ptr::Metadata;
use crate::{fmt, ptr};

/// Field Representing Type
#[unstable(feature = "field_representing_type_raw", issue = "none")]
#[lang = "field_representing_type"]
#[fundamental]
pub struct FieldRepresentingType<T: ?Sized, const VARIANT: u32, const FIELD: u32> {
    // We want this type to be invariant over `T`, because otherwise `field_of!(Struct<'short>,
    // field)` is a subtype of `field_of!(Struct<'long>, field)`. This subtype relationship does not
    // have an immediately obvious meaning and we want to prevent people from relying on it.
    _phantom: PhantomData<fn(T) -> T>,
}

impl<T: ?Sized, const VARIANT: u32, const FIELD: u32> fmt::Debug
    for FieldRepresentingType<T, VARIANT, FIELD>
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        enum Member {
            Name(&'static str),
            Index(u32),
        }
        impl fmt::Display for Member {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    Self::Name(name) => fmt::Display::fmt(name, f),
                    Self::Index(idx) => fmt::Display::fmt(idx, f),
                }
            }
        }
        let (variant, field) = const {
            use crate::mem::type_info::{self, Type, TypeKind};
            let type_id = type_info::of::<T>();
            match Type::of::<T>().kind {
                TypeKind::Struct => (None, Member::Name(type_id.field(0, FIELD as usize).name())),
                TypeKind::Tuple => (None, Member::Index(FIELD)),
                TypeKind::Enum => {
                    let variant_name = type_id.variant(VARIANT as usize).name();
                    let field_name = type_id.field(VARIANT as usize, FIELD as usize).name();
                    (Some(variant_name), Member::Name(field_name))
                }
                TypeKind::Union => (None, Member::Name(type_id.field(0, FIELD as usize).name())),
                _ => unreachable!(),
            }
        };
        let type_name = const { crate::any::type_name::<T>() };
        match variant {
            Some(variant) => write!(f, "field_of!({type_name}, {variant}.{field})"),
            None => write!(f, "field_of!({type_name}, {field})"),
        }
        // NOTE: if there are changes in the reflection work and the above no
        // longer compiles, then the following debug impl could also work in
        // the meantime:
        // ```rust
        // let type_name = const { type_name::<T>() };
        // write!(f, "field_of!({type_name}, {VARIANT}.{FIELD})")
        // ```
    }
}

impl<T: ?Sized, const VARIANT: u32, const FIELD: u32> Copy
    for FieldRepresentingType<T, VARIANT, FIELD>
{
}

impl<T: ?Sized, const VARIANT: u32, const FIELD: u32> Clone
    for FieldRepresentingType<T, VARIANT, FIELD>
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: ?Sized, const VARIANT: u32, const FIELD: u32> Default
    for FieldRepresentingType<T, VARIANT, FIELD>
{
    fn default() -> Self {
        Self { _phantom: PhantomData }
    }
}

impl<T: ?Sized, const VARIANT: u32, const FIELD: u32> Hash
    for FieldRepresentingType<T, VARIANT, FIELD>
{
    fn hash<H: Hasher>(&self, state: &mut H) {
        self._phantom.hash(state);
    }
}

impl<T: ?Sized, const VARIANT: u32, const FIELD: u32> PartialEq
    for FieldRepresentingType<T, VARIANT, FIELD>
{
    fn eq(&self, other: &Self) -> bool {
        self._phantom == other._phantom
    }
}

impl<T: ?Sized, const VARIANT: u32, const FIELD: u32> Eq
    for FieldRepresentingType<T, VARIANT, FIELD>
{
}

impl<T: ?Sized, const VARIANT: u32, const FIELD: u32> PartialOrd
    for FieldRepresentingType<T, VARIANT, FIELD>
{
    fn partial_cmp(&self, other: &Self) -> Option<crate::cmp::Ordering> {
        self._phantom.partial_cmp(&other._phantom)
    }
}

impl<T: ?Sized, const VARIANT: u32, const FIELD: u32> Ord
    for FieldRepresentingType<T, VARIANT, FIELD>
{
    fn cmp(&self, other: &Self) -> crate::cmp::Ordering {
        self._phantom.cmp(&other._phantom)
    }
}

/// Expands to the field representing type of the given field.
///
/// The container type may be a tuple, `struct`, `union` or `enum`. In the case of an enum, the
/// variant must also be specified. Only a single field is supported.
#[unstable(feature = "field_projections", issue = "145383")]
#[allow_internal_unstable(field_representing_type_raw, internal_syntax)]
#[diagnostic::on_unmatched_args(
    note = "this macro expects a container type and a field path, like `field_of!(Type, field)` or `field_of!(Enum, Variant.field)`"
)]
#[diagnostic::opaque]
// NOTE: when stabilizing this macro, we can never add new trait impls for `FieldRepresentingType`,
// since it is `#[fundamental]` and thus could break users of this macro, since the compiler expands
// it to `FieldRepresentingType<...>`. Thus stabilizing this requires careful thought about the
// completeness of the trait impls for `FieldRepresentingType`.
pub macro field_of($Container:ty, $($fields:expr)+ $(,)?) {
    k#field_of($Container, $($fields)+)
}

/// Type representing a field of a `struct`, `union`, `enum` variant or tuple.
///
/// # Safety
///
/// Given a valid value of type `Self::Base`, there exists a valid value of type `Self::Type` at
/// byte offset `OFFSET`
#[lang = "field"]
#[unstable(feature = "field_projections", issue = "145383")]
#[rustc_deny_explicit_impl]
#[rustc_dyn_incompatible_trait]
// NOTE: the compiler provides the impl of `Field` for `FieldRepresentingType` when it can guarantee
// the safety requirements of this trait. It also has to manually add the correct trait bounds on
// associated types (and the `Self` type). Thus any changes to the bounds here must be reflected in
// the old and new trait solver:
// - `fn assemble_candidates_for_field_trait` in
//   `compiler/rustc_trait_selection/src/traits/select/candidate_assembly.rs`, and
// - `fn consider_builtin_field_candidate` in
//   `compiler/rustc_next_trait_solver/src/solve/trait_goals.rs`.
pub unsafe trait Field: Send + Sync + Copy {
    /// The type of the base where this field exists in.
    #[lang = "field_base"]
    type Base;

    /// The type of the field.
    #[lang = "field_type"]
    type Type;

    /// The offset of the field in bytes.
    #[lang = "field_offset"]
    const OFFSET: usize = crate::intrinsics::field_offset::<Self>();
}

// TODO: change `Field` to be:
// ```
// // A subplace that is a field of a `struct`, `union`, `enum` variant or tuple.
// pub unsafe trait Field: Subplace {
//     /// The name of the field.
//     const NAME: &'static str;
// }
// ```

// TODO: `#[rustc_deny_explicit_impl]`?

/// A type representing a subplace of another type.
///
/// A *subplace* of a type (called the *source type*) is a typed subset of bits
/// that make up a valid value if the entire value is a valid value of the
/// source type.
///
/// # Examples
///
/// - Every field of every struct and tuple is a subplace.
/// - Every element or subslice of an array or slice is a subplace.
/// - For every enum, every field of a particular variant is a subplace of the
///   pattern type that restricts the enum to that variant.
/// - Every type has the "full subplace", which amounts to taking all bits and
///   the source type as the typed subset.
///
/// # Safety
///
/// - any valid value of type `Self::Source` contains a valid value of type
///   `Self::Target` at offset `Self::offset` when passed the correct metadata.
pub unsafe trait Subplace: Send + Sync + Copy {
    /// The type that contains this subplace.
    type Source: ?Sized;
    /// The type of the subplace.
    type Target: ?Sized;

    /// Offset the given pointer according to this subplace.
    ///
    /// # Safety
    ///
    /// the same as `ptr::add`
    unsafe fn offset_ptr(self, ptr: *const Self::Source) -> *const Self::Target;

    /// Compute the offset of this subplace for the given metadata.
    ///
    /// Note that if you have a raw pointer that you want to offset, it is
    /// better to use [`Self::offset_ptr`] than manually perform the offset
    /// with `add` and a `cast`. This is because that method allows better
    /// optimizations, as it is tagged as a field access.
    fn offset(self, metadata: Metadata<Self::Source>) -> (usize, Metadata<Self::Target>);
}

// TODO: replace with builtin impl
unsafe impl<F: Field> Subplace for F {
    type Source = F::Base;
    type Target = F::Type;

    unsafe fn offset_ptr(self, ptr: *const Self::Source) -> *const Self::Target {
        let (offset, meta) = self.offset(ptr::metadata(ptr));
        let ptr = unsafe { ptr.cast::<u8>().add(offset) };
        ptr::from_raw_parts(ptr, meta)
    }

    fn offset(self, base_meta: Metadata<F::Base>) -> (usize, Metadata<F::Type>) {
        (F::OFFSET, base_meta)
    }
}

/// A static subplace, whose offset does not depend on the metadata of the
/// source value.
///
/// # Safety
///
/// `Self::offset` must always return `(Self::OFFSET, Self::METADATA)`.
pub unsafe trait StaticSubplace: Subplace {
    /// The static offset of this subplace.
    const OFFSET: usize;
    /// The static metadata of this subplace.
    const METADATA: Metadata<Self::Target>;
}

/// A subplace that represents the entire source type.
pub struct FullSubplace<T: ?Sized>(PhantomData<fn() -> T>);

/// A subplace that is a const-eval indexing of an array.
pub struct ConstArrayIndex<T, const SIZE: usize, const IDX: usize>(PhantomData<fn() -> T>);

/// A subplace that is a runtime indexing of an array.
pub struct DynArrayIndex<T, const SIZE: usize>(usize, PhantomData<fn() -> T>);

/// A subplace that is a const-eval subslicing of an array.
pub struct ConstArraySlice<T, const SIZE: usize, const START: usize, const END: usize>(
    PhantomData<fn() -> T>,
);

/// A subplace that is a runtime subslicing of an array.
pub struct DynArraySlice<T, const SIZE: usize> {
    pub start: usize,
    pub end: usize,
    pub _phantom: PhantomData<fn() -> T>,
}

/// A subplace that is a runtime indexing of a slice.
pub struct SliceIndex<T>(usize, PhantomData<fn() -> T>);

/// A subplace that is a runtime subslicing of a slice.
pub struct Subslice<T> {
    pub start: usize,
    pub end: usize,
    pub _phantom: PhantomData<fn() -> T>,
}

impl<T: ?Sized> Clone for FullSubplace<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ?Sized> Copy for FullSubplace<T> {}
unsafe impl<T: ?Sized> Subplace for FullSubplace<T> {
    type Source = T;
    type Target = T;

    unsafe fn offset_ptr(self, ptr: *const Self::Source) -> *const Self::Target {
        ptr
    }

    fn offset(self, metadata: Metadata<Self::Source>) -> (usize, Metadata<Self::Target>) {
        (0, metadata)
    }
}

impl<T, const SIZE: usize, const IDX: usize> Clone for ConstArrayIndex<T, SIZE, IDX> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, const SIZE: usize, const IDX: usize> Copy for ConstArrayIndex<T, SIZE, IDX> {}
unsafe impl<T, const SIZE: usize, const IDX: usize> Subplace for ConstArrayIndex<T, SIZE, IDX> {
    type Source = [T; SIZE];
    type Target = T;

    unsafe fn offset_ptr(self, ptr: *const Self::Source) -> *const Self::Target {
        unsafe { &raw const (*ptr)[IDX] }
    }

    fn offset(self, (): Metadata<[T; SIZE]>) -> (usize, Metadata<T>) {
        (Self::OFFSET, Self::METADATA)
    }
}

unsafe impl<T, const SIZE: usize, const IDX: usize> StaticSubplace
    for ConstArrayIndex<T, SIZE, IDX>
{
    const OFFSET: usize = {
        // TODO: probably a good idea to extract this into a const function.
        // TODO: also perform these kinds of checks for the other types here.
        assert!(IDX < SIZE);

        let byte_size = SIZE.checked_mul(size_of::<T>());
        assert!(byte_size.is_some());
        assert!(byte_size.unwrap() <= isize::MAX as usize);

        IDX * size_of::<T>()
    };

    const METADATA: Metadata<Self::Target> = ();
}

impl<T, const SIZE: usize> DynArrayIndex<T, SIZE> {
    pub fn new(idx: usize) -> Result<Self, usize> {
        if idx < SIZE { Ok(Self(idx, PhantomData)) } else { Err(idx) }
    }
}

impl<T, const SIZE: usize> Clone for DynArrayIndex<T, SIZE> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, const SIZE: usize> Copy for DynArrayIndex<T, SIZE> {}

unsafe impl<T, const SIZE: usize> Subplace for DynArrayIndex<T, SIZE> {
    type Source = [T; SIZE];
    type Target = T;

    unsafe fn offset_ptr(self, ptr: *const Self::Source) -> *const Self::Target {
        unsafe { &raw const (*ptr)[self.0] }
    }

    fn offset(self, (): Metadata<[T; SIZE]>) -> (usize, Metadata<T>) {
        (self.0 * size_of::<T>(), ())
    }
}

impl<T, const SIZE: usize, const START: usize, const END: usize> Clone
    for ConstArraySlice<T, SIZE, START, END>
{
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, const SIZE: usize, const START: usize, const END: usize> Copy
    for ConstArraySlice<T, SIZE, START, END>
{
}

unsafe impl<T, const SIZE: usize, const START: usize, const END: usize> Subplace
    for ConstArraySlice<T, SIZE, START, END>
{
    type Source = [T; SIZE];
    type Target = [T];

    unsafe fn offset_ptr(self, ptr: *const Self::Source) -> *const Self::Target {
        unsafe { &raw const (*ptr)[START..END] }
    }

    fn offset(self, (): Metadata<[T; SIZE]>) -> (usize, Metadata<[T]>) {
        (Self::OFFSET, Self::METADATA)
    }
}

unsafe impl<T, const SIZE: usize, const START: usize, const END: usize> StaticSubplace
    for ConstArraySlice<T, SIZE, START, END>
{
    const OFFSET: usize = START * size_of::<T>();
    const METADATA: Metadata<Self::Target> = END - START;
}

impl<T, const SIZE: usize> Clone for DynArraySlice<T, SIZE> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, const SIZE: usize> Copy for DynArraySlice<T, SIZE> {}
unsafe impl<T, const SIZE: usize> Subplace for DynArraySlice<T, SIZE> {
    type Source = [T; SIZE];
    type Target = [T];

    unsafe fn offset_ptr(self, ptr: *const Self::Source) -> *const Self::Target {
        unsafe { &raw const (*ptr)[self.start..self.end] }
    }

    fn offset(self, (): Metadata<[T; SIZE]>) -> (usize, Metadata<[T]>) {
        (self.start * size_of::<T>(), self.end - self.start)
    }
}

impl<T> Clone for SliceIndex<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SliceIndex<T> {}
unsafe impl<T> Subplace for SliceIndex<T> {
    type Source = [T];
    type Target = T;

    unsafe fn offset_ptr(self, ptr: *const Self::Source) -> *const Self::Target {
        unsafe { &raw const (*ptr)[self.0] }
    }

    fn offset(self, len: Metadata<[T]>) -> (usize, Metadata<T>) {
        (self.0 * size_of::<T>(), ())
    }
}

impl<T> Clone for Subslice<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Subslice<T> {}
unsafe impl<T> Subplace for Subslice<T> {
    type Source = [T];
    type Target = [T];

    unsafe fn offset_ptr(self, ptr: *const Self::Source) -> *const Self::Target {
        unsafe { &raw const (*ptr)[self.start..self.end] }
    }

    fn offset(self, len: Metadata<[T]>) -> (usize, Metadata<[T]>) {
        (self.start * size_of::<T>(), self.end - self.start)
    }
}
