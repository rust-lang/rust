//! MVP for exposing compile-time information about types in a
//! runtime or const-eval processable way.
//!
//! # SemVer considerations
//!
//! Some reflection APIs make implementation details which are normally hidden observable to
//! downstream code. Changes to such implementation details are not covered by SemVer, meaning
//! those changes aren't considered "breaking". As a consequence, code using reflection APIs
//! which aren't covered by SemVer could break between compilations.
//!
//! An example of an API which isn't covered by SemVer is [`TypeId::size`]. It could cause problems when
//! a reflection tool is applied to a type and the size of the type changes. The reflection tool could break
//! if it doesn't handle the size change properly. However, the crate from which the type is originating is
//! still adhering to SemVer and is free to make such a change at any time. If the reflection tool breaks,
//! it's not the fault of the crate which owns the type but instead the fault of the consumer which uses
//! [`TypeId::size`] without handling size changes properly!
//!
//! Where possible, the reflection API makes issues like these impossible, still there are a few methods
//! where you need to handle this yourself. The documentation of these methods features a clear warning
//! about what consumers must not rely on to prevent a "hazardous" usage of the API. It's the consumer's
//! responsibility to uphold this contract.
//!
//! # Field/Variant order
//!
//! The reflection API only exposes the fields and variants of `struct`s, `enum`s and `union`s
//! sorted **alphabetically** by their names.
//!
//! ```
//! enum Enum {
//!     Foo,  // variant index == 1, since `Foo` comes second in alphabetic order
//!     Bar { // variant index == 0, since `Bar` comes first in alphabetic order
//!         a: (), // field index == 0 in `Bar`, since `a` comes first in alphabetic order
//!         b: (), // field index == 1 in `Bar`, since `b` comes second in alphabetic order
//!     }
//! }
//! ```
//!
//! When using macros to generate fields or variants, it can occur that multiple fields have the same name
//! but from different [hygiene contexts](https://lukaswirth.dev/tlborm/syntax-extensions/hygiene.html).
//!
//! ```
//! #![feature(decl_macro)]
//!
//! macro struct_with_x($field:ident) {
//!     struct Struct {
//!         $field: u32,
//!         x: u32,
//!     }
//! }
//!
//! // This expands to `struct Struct { x: u32, x: u32 }`, but the two
//! // fields have different hygiene contexts and are thus distinct.
//! struct_with_x!(x);
//! ```
//!
//! <div class="warning">
//! For fields and variants of the same name, originating from different hygiene contexts,
//! the sorting by their names still preserves the original order. Consumers must not rely
//! on this order, as it could change between compilations!
//! </div>
//!

use crate::any::TypeId;
use crate::marker::{DiscriminantKind, PointeeSized};
use crate::mem::{Alignment, Discriminant};
use crate::ops::Code;
use crate::ptr::{DynMetadata, NonNull};
use crate::{fmt, intrinsics};

/// This function is not called directly instead a pointer to a monomorphized
/// instance of it is returned by [`TypeId::variant_getter`].
///
/// # Errors
/// It's an ICE to call this with anything not an enum. This is guarded for
/// by [`TypeId::variant_getter`].
///
/// # Safety
///
/// See [`TypeId::variant_getter`] on how to safely use this function.
#[lang = "variant_getter"]
unsafe fn variant_getter<T>(val: *const ()) -> VariantId
where
    <T as DiscriminantKind>::Discriminant: 'static,
{
    // SAFETY: up to the caller to uphold, documented in `TypeId::variant_getter`.
    let v: &T = unsafe { &*val.cast::<T>() };
    let discriminant = core::mem::discriminant(v);
    let lookup_table: &'static [<T as DiscriminantKind>::Discriminant] =
        const { intrinsics::reflection::type_id_variant_lookup_table::<T>() };

    if lookup_table.is_empty() {
        // for types other then enums the table will be empty
        return VariantId { base: const { of::<T>() }, variant: 0 };
    }

    let variant = lookup_table
        .iter()
        .position(|d| Discriminant(*d) == discriminant)
        .expect("table contains all possible discriminants");
    VariantId { base: const { of::<T>() }, variant }
}

/// Compile-time type information.
#[derive(Debug)]
#[non_exhaustive]
#[lang = "type_kind"]
#[unstable(feature = "type_info", issue = "146922")]
pub enum TypeKind {
    /// Tuples.
    Tuple,
    /// Arrays.
    Array,
    /// Slices.
    Slice,
    /// Dynamic Traits.
    DynTrait,
    /// Structs.
    Struct,
    /// Enums.
    Enum,
    /// Unions.
    Union,
    /// Primitive boolean type.
    Bool,
    /// Primitive character type.
    Char,
    /// Primitive signed and unsigned integer type.
    Int,
    /// Primitive floating-point type.
    Float,
    /// String slice type.
    Str,
    /// References.
    Reference,
    /// Pointers.
    Pointer,
    /// Function pointers.
    FnPtr,
    /// Never type.
    Never,
    /// FIXME(#146922): add all the common types
    /// non exhaustive list
    /// - Type (type alias)
    Other,
}

/// Info of a trait implementation, you can retrieve the vtable with [Self::get_vtable]
#[derive(Debug, PartialEq, Eq)]
#[unstable(feature = "type_info", issue = "146922")]
pub struct TraitImpl<T: PointeeSized> {
    pub(crate) vtable: DynMetadata<T>,
}

impl<T: PointeeSized> TraitImpl<T> {
    /// Gets the raw vtable for type reflection mapping
    pub const fn get_vtable(&self) -> DynMetadata<T> {
        self.vtable
    }
}

impl TypeId {
    /// Compute the type information of a concrete type.
    /// It can only be called at compile time.
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn info(self) -> TypeKind {
        intrinsics::reflection::type_id_type_of(self)
    }
}

impl TypeKind {
    /// Returns the type information of the generic type parameter.
    ///
    /// Note: Unlike `TypeId`s obtained via `TypeId::of`, the `Type`
    /// struct and its fields contain `TypeId`s that are not necessarily
    /// derived from types that outlive `'static`. This means that using
    /// the `TypeId`s (transitively) obtained from this function will
    /// be able to break invariants that other `TypeId` consuming crates
    /// may have assumed to hold.
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    pub const fn of<T: ?Sized>() -> Self {
        const { intrinsics::reflection::type_id::<T>().info() }
    }
}

// FIXME(reflection): get rid of the static lifetime bound on TypeId and remove this function.
/// Returns the [TypeId] of the generic type parameter.
///
/// This is identical to [TypeId::of] but without the static lifetime bound. It will be removed
/// in the future.
#[must_use]
#[unstable(feature = "type_info", issue = "146922")]
#[rustc_const_unstable(feature = "type_info", issue = "146922")]
pub const fn of<T: ?Sized>() -> TypeId {
    const { intrinsics::reflection::type_id::<T>() }
}

/// Compile-time type information about dynamic traits.
/// FIXME(#146922): Add super traits and generics
#[derive(Debug)]
#[non_exhaustive]
#[lang = "DynTrait"]
#[unstable(feature = "type_info", issue = "146922")]
pub struct DynTrait {
    /// The predicates of  a dynamic trait.
    pub predicates: &'static [DynTraitPredicate],
}

/// Compile-time type information about a dynamic trait predicate.
#[derive(Debug)]
#[non_exhaustive]
#[unstable(feature = "type_info", issue = "146922")]
pub struct DynTraitPredicate {
    /// The type of the trait as a dynamic trait type.
    pub trait_ty: Trait,
}

/// Compile-time type information about a trait.
#[derive(Debug)]
#[non_exhaustive]
#[unstable(feature = "type_info", issue = "146922")]
pub struct Trait {
    /// The TypeId of the trait as a dynamic type
    pub ty: TypeId,
    /// Whether the trait is an auto trait
    pub is_auto: bool,
}

/// Compile-time type information about instantiated generics of structs, enum and union variants.
#[derive(Debug)]
#[non_exhaustive]
#[unstable(feature = "type_info", issue = "146922")]
#[lang = "type_info_generic"]
pub enum Generic {
    /// Lifetimes.
    Lifetime(Lifetime),
    /// Types.
    Type(GenericType),
    /// Const parameters.
    Const(Const),
}

/// Compile-time type information about generic lifetimes.
#[derive(Debug)]
#[non_exhaustive]
#[unstable(feature = "type_info", issue = "146922")]
pub struct Lifetime {
    // No additional information to provide for now.
}

/// Compile-time type information about instantiated generic types.
#[derive(Debug)]
#[non_exhaustive]
#[unstable(feature = "type_info", issue = "146922")]
pub struct GenericType {
    /// The type itself.
    pub ty: TypeId,
}

/// Compile-time type information about generic const parameters.
#[derive(Debug)]
#[non_exhaustive]
#[unstable(feature = "type_info", issue = "146922")]
pub struct Const {
    /// The const's type.
    pub ty: TypeId,
}

/// Compile-time type information about string slice types.
#[derive(Debug)]
#[non_exhaustive]
#[unstable(feature = "type_info", issue = "146922")]
pub struct Str {
    // No additional information to provide for now.
}

#[derive(Debug)]
#[lang = "FnPtr"]
#[unstable(feature = "type_info", issue = "146922")]
/// Function pointer, e.g. fn(u8),
pub struct FnPtr {
    is_unsafe: bool,
    abi: Abi,
    inputs: &'static [TypeId],
    output: TypeId,
    variadic: bool,
    // FIXME(splat): should these fields be private, or merged into an Option<u8/u16>?
    /// Is any function argument splatted?
    is_splatted: bool,

    splatted_index: u8,
}

impl FnPtr {
    /// Returns the splatted function argument index, or `None` if no argument is splatted.
    ///
    /// e.g. in `fn overload(a: u8, #[rustc_splat] b: (f32, usize))` the index is 1,
    /// and it can be called as `overload(a, 1.0, 2)`.
    pub const fn splatted(&self) -> Option<u8> {
        if self.is_splatted { Some(self.splatted_index) } else { None }
    }
    /// Whether this function is variadic, e.g. extern "C" fn add(n: usize, mut args: ...);
    pub const fn is_variadic(&self) -> bool {
        self.variadic
    }
    /// whether this refers to an unsafe function.
    pub const fn is_unsafe(&self) -> bool {
        self.is_unsafe
    }
    /// Returns the application binary interface. For example extern "C".
    pub const fn abi(&self) -> Abi {
        self.abi
    }
    /// The types of the functions parameters
    pub const fn inputs(&self) -> &'static [TypeId] {
        self.inputs
    }
    /// List of the types returned by the function. For a function with no output
    /// specified this returns `TypeId::of<()>`.
    pub const fn output(&self) -> TypeId {
        self.output
    }
}

#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[unstable(feature = "type_info", issue = "146922")]
/// Abi of [FnPtr]
pub enum Abi {
    /// Named abi, e.g. extern "custom", "stdcall" etc.
    Named(&'static str),

    /// Default
    #[default]
    ExternRust,

    /// C-calling convention
    ExternC,
}

impl TypeId {
    /// Returns `true` if the type represented by this `TypeId` is an signed integer.
    ///
    /// For everything else this returns false.
    ///
    /// # Examples
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// assert_eq!(const { TypeId::of::<i32>().is_signed() }, true);
    /// assert_eq!(const { TypeId::of::<u8>().is_signed() }, false);
    /// assert_eq!(const { TypeId::of::<bool>().is_signed() }, false);
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn is_signed(self) -> bool {
        intrinsics::reflection::type_id_is_signed(self)
    }

    /// When called on a `TypeId` representing an array or slice this returns the type of each
    /// element otherwise this returns `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// assert_eq!(const { TypeId::of::<[u32; 16]>().element_ty() }, Some(TypeId::of::<u32>()));
    /// assert_eq!(const { TypeId::of::<u8>().element_ty() }, None); // not an array or slice
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn element_ty(self) -> Option<TypeId> {
        intrinsics::reflection::type_id_element_ty(self)
    }

    /// Given a `TypeId` that represents a dyn trait returns an
    /// [`DynTrait`]. When called on something else this returns `None`.
    ///
    /// # Examples
    ///
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    /// use std::fmt::Debug;
    ///
    /// #[derive(Debug)]
    /// struct A;
    ///
    /// const {
    ///     let dyn_id = TypeId::of::<dyn Debug + Send>();
    ///     let predicates = dyn_id.dyn_trait().unwrap().predicates;
    ///
    ///     let debug_ty = predicates[0].trait_ty.ty;
    ///     let send_ty = predicates[1].trait_ty.ty;
    ///
    ///     let type_id = TypeId::of::<A>();
    ///
    ///     assert!(type_id.trait_info_of_trait_type_id(debug_ty).is_some());
    ///     assert!(type_id.trait_info_of_trait_type_id(send_ty).is_none());
    /// }
    /// ```
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn dyn_trait(self) -> Option<DynTrait> {
        intrinsics::reflection::type_id_dyn_trait(self)
    }

    /// When called on a `TypeId` representing an array this returns the length of the array in
    /// all other cases this returns zero.
    ///
    /// # Examples
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// assert_eq!(const { TypeId::of::<[u32; 16]>().array_len() }, 16);
    /// assert_eq!(const { TypeId::of::<u8>().array_len() }, 0); // not an array
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn array_len(self) -> usize {
        intrinsics::reflection::type_id_array_len(self)
    }

    /// Returns the size of the type represented by this `TypeId`. `None` if it is unsized.
    ///
    /// <div class="warning">
    /// Code consuming the size of a `struct`, `enum` or `union` could break after adding
    /// a new private field to the type. Adding new private fields is not covered by
    /// SemVer and it's the consumer's responsibility to properly handle such changes.
    /// </div>
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// assert_eq!(const { TypeId::of::<u32>().size() }, Some(4));
    /// assert_eq!(const { TypeId::of::<[u8; 16]>().size() }, Some(16));
    ///
    /// // The size of `StaticList` could change when changing its private field.
    /// struct StaticList([u8; 16]);
    ///
    /// let Some(16) = (const { TypeId::of::<StaticList>().size() }) else {
    ///     return println!("Size of `StaticList` changed!")
    /// };
    /// // ...
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn size(self) -> Option<usize> {
        intrinsics::reflection::type_id_size_of(self)
    }

    /// Returns the alignment of the type represented by this `TypeId`.
    ///
    /// # Examples
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// assert_eq!(const { TypeId::of::<u32>().alignment().as_usize() }, 4);
    /// assert_eq!(const { TypeId::of::<[u8; 16]>().alignment().as_usize() }, 1);
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn alignment(self) -> Alignment {
        // SAFETY: we're getting an Align from the type system which is always a power of two
        // already. We don't expect that to ever change.
        unsafe { Alignment::new_unchecked(intrinsics::reflection::type_id_align_of(self)) }
    }

    /// Returns the number of variants of the type represented by this `TypeId`.
    ///
    /// For enums, this is the number of variants.
    /// For structs and unions, this is always 1.
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// assert_eq!(const { TypeId::of::<Option<()>>().variants() }, 2);
    ///
    /// struct Unit;
    /// struct Point {
    ///     x: u32,
    ///     y: u32,
    /// }
    /// assert_eq!(const { TypeId::of::<Unit>().variants() }, 1);
    /// assert_eq!(const { TypeId::of::<Point>().variants() }, 1);
    /// assert_eq!(const { TypeId::of::<(f32, f32)>().variants() }, 1);
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn variants(self) -> usize {
        intrinsics::reflection::type_id_variants(self)
    }

    // FIXME(reflection): make the errors nicer. This is a wider problem,
    // TypeId::fields has nice errors in the docs but those are not the ones shown
    // by rustc.
    /// Returns the variant representing type at the given index of the type represented by this `TypeId`. Use it to
    /// get the name of an enum variant or check whether it is non_exhaustive.
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// enum Enum {
    ///     Unit,
    ///     Tuple(u32, u64),
    ///     #[non_exhaustive]
    ///     Struct { x: u32, y: u32, z: String },
    /// }
    /// assert_eq!(const { TypeId::of::<Enum>().variant(0).name() }, "Struct");
    /// assert_eq!(const { TypeId::of::<Enum>().variant(1).name() }, "Tuple");
    ///
    /// assert_eq!(const { TypeId::of::<Enum>().variant(0).non_exhaustive() }, true);
    /// assert_eq!(const { TypeId::of::<Enum>().variant(1).non_exhaustive() }, false);
    /// ```
    ///
    /// For information about the order in which variants are exposed, see [Field/Variant order](self#fieldvariant-order).
    ///
    /// For enums, variant indices are always `0..variant_count`, regardless of any custom discriminants that may have been defined.
    /// `struct`s, `tuples`, and `union`s are considered to have a single variant with variant index zero.
    ///
    /// Calling variant on the TypeId for a struct will be treated as a compile-time error. The same
    /// is true for out-of-bounds indexing on an enum.
    ///
    /// ```compile_fail,E0080
    /// # #![feature(type_info)]
    /// # use std::any::TypeId;
    /// #
    /// # struct Point {
    /// #     x: u32,
    /// #     y: u32,
    /// # }
    /// # enum Enum {
    /// #     Unit,
    /// #     Tuple(u32, u64),
    /// #     Struct { x: u32, y: u32, z: String },
    /// # }
    /// const {
    ///     _ = TypeId::of::<Point>().variant(0); // error: cannot get the variant of a struct
    ///     _ = TypeId::of::<Enum>().variant(10); // error: indexing out of bounds: the len is 3 but the index is 10
    /// }
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn variant(self, variant_index: usize) -> VariantId {
        intrinsics::reflection::type_id_fields(self, variant_index);
        VariantId { base: self, variant: variant_index }
    }

    /// Returns the number of public fields at the given `variant_index` of the type represented by this `TypeId`.
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// assert_eq!(const { TypeId::of::<u32>().fields(0) }, 0);
    ///
    /// struct Point {
    ///     pub x: u32,
    ///     y: u32,
    ///     pub z: u16,
    /// }
    /// assert_eq!(const { TypeId::of::<Point>().fields(0) }, 2);
    ///
    /// pub enum Enum {
    ///     Unit,
    ///     Tuple(u32, u64),
    ///     Struct { x: u32, y: u32, z: String },
    /// }
    /// assert_eq!(const { TypeId::of::<Enum>().fields(0) }, 3);
    /// assert_eq!(const { TypeId::of::<Enum>().fields(1) }, 2);
    /// assert_eq!(const { TypeId::of::<Enum>().fields(2) }, 0);
    /// ```
    ///
    /// For information about the order in which variants are exposed, see [Field/Variant order](self#fieldvariant-order).
    ///
    /// For enums, variant indices are always `0..variant_count`, regardless of any custom discriminants that may have been defined.
    /// `struct`s, `tuples`, and `union`s are considered to have a single variant with variant index zero.
    ///
    /// Out-of-bounds indexing will be treated as a compile-time error.
    ///
    /// ```compile_fail,E0080
    /// # #![feature(type_info)]
    /// # use std::any::TypeId;
    /// #
    /// # struct Point {
    /// #     pub x: u32,
    /// #     pub y: u32,
    /// # }
    /// # enum Enum {
    /// #     Unit,
    /// #     Tuple(u32, u64),
    /// #     Struct { x: u32, y: u32, z: String },
    /// # }
    /// const {
    ///     _ = TypeId::of::<Point>().fields(10); // error: indexing out of bounds: the len is 2 but the index is 10
    ///     _ = TypeId::of::<Enum>().fields(10); // error: indexing out of bounds: the len is 3 but the index is 10
    /// }
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    // FIXME(type_info): Add enum variant pattern types and use them to represent individual variants
    // Then add a `variant` method to get a wrapper around such a pattern type (similar to the FRT
    // type we have) and add methods on that. It's the only way to really sensibly represent
    // things like `non_exhaustive` which can be applied to variants as well.
    pub fn fields(self, variant_index: usize) -> usize {
        intrinsics::reflection::type_id_fields(self, variant_index)
    }

    /// Returns the field representing type at the given public index of the type represented by this `TypeId`.
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// struct Point {
    ///     pub x: u32,
    ///     y: u32,
    ///     pub z: u16,
    /// }
    /// assert_eq!(const { TypeId::of::<Point>().field(0, 0).type_id() }, TypeId::of::<u32>()); // `x` field
    /// assert_eq!(const { TypeId::of::<Point>().field(0, 1).type_id() }, TypeId::of::<u16>()); // `z` field
    ///
    /// pub enum Enum {
    ///     Unit,
    ///     Tuple(u32, u64),
    ///     Struct { x: u32, y: u32, z: String },
    /// }
    /// assert_eq!(const { TypeId::of::<Enum>().field(0, 2).type_id() }, TypeId::of::<String>());
    /// assert_eq!(const { TypeId::of::<Enum>().field(1, 0).type_id() }, TypeId::of::<u32>());
    /// ```
    ///
    /// This API can only be used to query **public** fields.
    /// For information about the order in which fields and variants are exposed, see
    /// [Field/Variant order](self#fieldvariant-order).
    ///
    /// For enums, variant indexes are always `0..variant_count`, regardless of any custom discriminants that may have been defined.
    /// `struct`s, `tuples`, and `union`s are considered to have a single variant with variant index zero.
    ///
    /// As for field indexes, they are always `0..public_field_count`, where `public_field_count` is the amount of fields
    /// which are publicly accessible.
    ///
    /// Out-of-bounds indexing will be treated as a compile-time error.
    ///
    /// ```compile_fail,E0080
    /// # #![feature(type_info)]
    /// # use std::any::TypeId;
    /// #
    /// # struct Point {
    /// #     pub x: u32,
    /// #     pub y: u32,
    /// # }
    /// # pub enum Enum {
    /// #     Unit,
    /// #     Tuple(u32, u64),
    /// #     Struct { x: u32, y: u32, z: String },
    /// # }
    /// const {
    ///     _ = TypeId::of::<Point>().field(0, 10); // error: indexing out of bounds: the len is 2 but the index is 10
    ///     _ = TypeId::of::<Enum>().field(0, 10); // error: indexing out of bounds: the len is 3 but the index is 10
    /// }
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn field(self, variant_index: usize, field_index: usize) -> FieldId {
        FieldId {
            frt_type_id: intrinsics::reflection::type_id_field_representing(
                self,
                variant_index,
                field_index,
            ),
        }
    }

    /// Returns a non empty string when given a `TypeId` which represents a named item such
    /// as struct, enum or trait. Otherwise returns an empty string.
    /// ```
    /// #![feature(type_info)]
    /// # use std::any::TypeId;
    ///
    /// struct Kitty;
    /// enum Color {}
    /// trait Cute {}
    ///
    /// assert_eq!(const { TypeId::of::<Kitty>().name() },"Kitty");
    /// assert_eq!(const { TypeId::of::<Vec<Kitty>>().name() },"Vec");
    /// assert_eq!(const { TypeId::of::<Color>().name() }, "Color");
    /// assert_eq!(const { TypeId::of::<dyn Cute>().name() }, "Cute");
    ///
    /// assert_eq!(const { TypeId::of::<()>().name() }, "");
    /// assert_eq!(const { TypeId::of::<fn(u8)>().name() }, "");
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn name(self) -> &'static str {
        intrinsics::reflection::type_id_name(self)
    }

    /// Returns whether a type is marked with `#[non_exhaustive]`.
    /// Returns `false` for everything but adts.
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn non_exhaustive(self) -> bool {
        intrinsics::reflection::type_id_non_exhaustive(self)
    }

    /// Returns a list of generic parameters of the type.
    /// Returns an empty slice for everything that doesn't have generics.
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn generics(self) -> &'static [Generic] {
        intrinsics::reflection::type_id_generics(self)
    }

    /// Given a `TypeId` that represents a pointer this returns the `TypeId`
    /// which that pointer points to. When called on anything else this returns
    /// None.
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// assert_eq!(
    ///     const { TypeId::of::<&i32>().points_to() },
    ///     const { Some(TypeId::of::<i32>()) },
    /// );
    ///
    /// assert_eq!(
    ///     const { TypeId::of::<*const i32>().points_to() },
    ///     const { Some(TypeId::of::<i32>()) },
    /// );
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn points_to(self) -> Option<TypeId> {
        intrinsics::reflection::type_id_points_to(self)
    }

    /// Given a `TypeId` that represents a pointer returns whether that pointer is mutable.
    /// When called on anything else this returns `false`.
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// assert!(const { TypeId::of::<&mut i32>().points_mutably() });
    /// assert!(const { !TypeId::of::<&i32>().points_mutably() });
    ///
    /// assert!(!const { TypeId::of::<*const i32>().points_mutably() });
    /// assert!(const { TypeId::of::<*mut i32>().points_mutably() });
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn points_mutably(self) -> bool {
        intrinsics::reflection::type_id_points_mutably(self)
    }

    /// Given a `TypeId` that represents a function pointer returns an
    /// [`FnPtr`]. When called on something else this returns `None`.
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    /// use std::mem::type_info::{Abi, FnPtr};
    ///
    /// const F: FnPtr = TypeId::of::<fn(u8, u16) -> usize>()
    ///     .function_ptr()
    ///     .expect("TypeId of a function ptr");
    ///
    /// assert!(F.inputs() == [TypeId::of::<u8>(), TypeId::of::<u16>()]);
    /// assert!(F.output() == TypeId::of::<usize>());
    /// assert!(F.abi() == Abi::default());
    /// ```
    /// ```
    /// #![feature(type_info)]
    /// # use std::any::TypeId;
    /// # use std::mem::type_info::{Abi, FnPtr};
    /// #
    /// const F: FnPtr = TypeId::of::<unsafe fn()>()
    ///     .function_ptr()
    ///     .expect("TypeId of a function ptr");
    ///
    /// assert!(F.inputs() == []);
    /// assert!(F.output() == TypeId::of::<()>());
    /// assert!(F.abi() == Abi::default());
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn function_ptr(self) -> Option<FnPtr> {
        intrinsics::reflection::type_id_function_ptr(self)
    }

    /// Given given a `TypeId`, which represents a structure, enum or union returns a list of attributes.
    /// Only the attributes of tools marked as `reflect` are returned, all other attributes are excluded.
    /// The attributes are in a string representation.
    ///
    /// ```
    /// #![feature(type_info)]
    /// #![feature(register_tool)]
    /// #![register_tool(foo(reflect))]
    /// # use std::any::TypeId;
    ///
    /// #[foo::a(1, false)]
    /// #[foo::bar=123]
    /// struct A;
    ///
    /// assert_eq!(const { TypeId::of::<A>().reflected_attrs() }, ["#[foo::a(1, false)]", "#[foo::bar = 123]"]);
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn reflected_attrs(self) -> &'static [&'static str] {
        intrinsics::reflection::type_id_reflected_attrs(self)
    }

    /// Returns the raw documentation attributes when given a `TypeId` which represents a structure, enumeration or union.
    ///
    /// <div class="warning">
    /// Code consuming the documentation of a type could break after small changes
    /// to the documentation (e.g., a spell check). Documentation changes aren't covered
    /// by SemVer and it's the consumer's responsibility to properly handle such changes.
    /// </div>
    ///
    /// ```
    /// #![feature(type_info)]
    /// # use std::any::TypeId;
    ///
    /// /// The area of a circle.
    /// ///
    /// /// # Formula
    /// ///
    /// /// `pi * r^2`
    /// struct CircleArea(f32);
    ///
    /// /// Extract the first non-empty line after `# Formula`.
    /// /// Returns [`None`] if docs are missing or don't contain
    /// /// a `# Formula`.
    /// fn formula(docs: &[&'static str]) -> Option<&'static str> {
    ///     let mut lines = docs.iter().map(|s| s.trim()).filter(|s| !s.is_empty());
    ///     lines.find(|&line| line == "# Formula")?;
    ///     lines.next()
    /// }
    ///
    /// match formula(const { TypeId::of::<CircleArea>().docs() }) {
    ///     Some(formula) => println!("Formula: {formula}"),
    ///     None => println!("Missing formula"),
    /// }
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn docs(self) -> &'static [&'static str] {
        intrinsics::reflection::type_id_docs(self)
    }

    /// Returns a function pointer of type `P` to the function item type `TypeId` represents. Returns `None` if `TypeId` is
    /// not a function item or if `P` does not match the function's pointer type.
    ///
    /// Note: Querying function pointers with early bound variables is currently not supported and will return `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// #![feature(type_info)]
    /// # use std::any::TypeId;
    ///
    /// struct Bar;
    /// impl Bar {
    ///     fn add_one(x: i32) -> i32 { x + 1 }
    /// }
    ///
    /// let ptr = const {
    ///     let fn_ty = TypeId::of::<Bar>().get_impl_fn_ty("add_one").unwrap();
    ///     fn_ty.fn_def_to_fn_ptr::<fn(i32) -> i32>().unwrap()
    /// };
    /// assert_eq!(ptr(41), 42);
    /// ```
    ///
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn fn_def_to_fn_ptr<P>(self) -> Option<P> {
        intrinsics::reflection::type_id_fn_def_to_fn_ptr::<P>(self)
    }

    /// Returns a `NonNull<Code>` to the function type `TypeId` represents. Returns `None` if `TypeId` is not a function item.
    ///
    /// # Examples
    ///
    /// ```
    /// #![feature(type_info)]
    /// #![feature(fn_static)]
    /// # use std::any::TypeId;
    /// # use std::ops::{Code, FnPtr};
    /// # use std::ptr::NonNull;
    ///
    /// struct Bar;
    /// impl Bar {
    ///     fn add_one(x: i32) -> i32 {
    ///         x + 1
    ///     }
    /// }
    ///
    /// let add_one_ptr: NonNull<Code> = const {
    ///     let fn_ty = TypeId::of::<Bar>().get_impl_fn_ty("add_one").unwrap();
    ///     fn_ty.fn_def_to_code().unwrap()
    /// };
    ///
    /// type AddOneFn = fn(i32) -> i32;
    ///
    /// let add_one = unsafe { <fn(i32) -> i32>::from_ptr(add_one_ptr) };
    /// assert!(add_one(66) == 67);
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn fn_def_to_code(self) -> Option<NonNull<Code>> {
        intrinsics::reflection::type_id_fn_def_to_code(self)
    }

    /// Returns the `TypeId` of a non generic function item type of an inherently associated function named `name` on the struct, enum or union that
    /// `TypeId` represents. Returns `None` if no such inherent function exists, or if `self` does not represent a struct, enum or union.
    ///
    /// Note: Querying such a function item declared in an `impl` block generic over a lifetime currently is not supported and will return `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// #![feature(type_info, const_cmp, const_trait_impl)]
    /// # use std::any::TypeId;
    /// # const fn type_id_of_val<T: 'static>(_: &T) -> TypeId { TypeId::of::<T>() }
    ///
    /// struct Bar;
    /// impl Bar {
    ///     fn one() -> i32 { 1 }
    /// }
    ///
    /// const {
    ///     let fn_ty = TypeId::of::<Bar>().get_impl_fn_ty("one").unwrap();
    ///     assert!(fn_ty == type_id_of_val(&Bar::one));
    /// };
    /// ```
    ///
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn get_impl_fn_ty(self, name: &'static str) -> Option<Self> {
        intrinsics::reflection::type_id_get_impl_fn_ty(self, name)
    }

    /// Returns the `TypeId` and raw data pointer to the value of an inhernelty associated constant named `name` on the struct, enum or union that
    /// `TypeId` represents. Returns `None` if no such inherent constant exists, or if `self` does not represent a struct, enum or union.
    ///
    /// The returned `*const ()` pointer points to the constant's value and can be cast to the type of `TypeId`.
    ///
    /// Note: Querying such a constant item declared in an `impl` block generic over a lifetime currently is not supported and will return `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// #![feature(type_info, const_cmp, const_trait_impl)]
    /// # use std::any::TypeId;
    ///
    /// struct Bar;
    /// impl Bar {
    ///     const ANSWER: i32 = 42;
    /// }
    ///
    /// const {
    ///     let (ty, ptr) = TypeId::of::<Bar>().get_impl_const("ANSWER").unwrap();
    ///     assert!(ty == TypeId::of::<i32>());
    ///     assert!(unsafe { *(ptr as *const i32) } == 42);
    /// };
    /// ```
    ///
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn get_impl_const(self, name: &'static str) -> Option<(Self, *const ())> {
        intrinsics::reflection::type_id_get_impl_const(self, name)
    }

    /// When called on a `TypeId` representing some enum `T` this returns a function pointer
    /// which can be used to get the `VariantId` of an instance of `T` at runtime.
    ///
    /// When given a `TypeId` for something which does not represent an enum the returned
    /// function can still be called. It will then return the same as
    /// [`TypeId::variant(0)`](TypeId::variant).
    ///
    /// We recommend checking the [`VariantId`] you get from the returned function corresponds to
    /// the type you expect by checking its `TypeId`.
    ///
    /// # Safety
    ///
    /// While calling this function is completely safe the returned function pointer
    /// must only be provided a pointer which may be converted to a reference to `T`.
    /// See [pointer-to-reference-conversion](https://doc.rust-lang.org/stable/std/ptr/index.html#pointer-to-reference-conversion) for the requirements.
    ///
    /// Providing the returned function with anything else is undefined behavior.
    ///
    /// # Examples
    ///
    /// ```
    /// # #![feature(const_trait_impl)]
    /// # #![feature(const_heap)]
    /// # #![feature(type_info)]
    /// use std::any::TypeId;
    /// enum Kitty {
    ///     Sleepy,
    ///     Playful,
    ///     Cuddly,
    /// }

    /// let names = const {
    ///     let type_id = TypeId::of::<Kitty>();
    ///     let mut names = Vec::new();

    ///     while names.len() < type_id.variants() {
    ///         let variant_id = type_id.variant(names.len());
    ///         names.push((variant_id, variant_id.name()));
    ///     }
    ///     names.const_make_global()
    /// };
    /// let variant_getter = const { TypeId::of::<Kitty>().variant_getter() };

    /// let kitty = Kitty::Playful;
    /// // Normally when using the getter you are manually offsetting pointers and you have no type.
    /// // We'll pretend here for brevity.
    /// let kitty_ptr = &kitty as *const Kitty;
    /// let kitty_ptr = kitty_ptr.cast::<()>();

    /// let variant_id = unsafe { variant_getter(kitty_ptr) };
    /// debug_assert_eq!(variant_id.type_id(), const { TypeId::of::<Kitty>() });
    ///
    /// let kitty_is_feeling = names
    ///     .iter()
    ///     .find(|(id, _)| *id == variant_id)
    ///     .map(|(_, variant_name)| *variant_name)
    ///     .expect("We have a list of steps for each VariantId")
    ///     .to_lowercase();

    /// assert_eq!(kitty_is_feeling, "playful");
    /// ```
    ///
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn variant_getter(self) -> unsafe fn(*const ()) -> VariantId {
        intrinsics::reflection::type_id_variant_getter(self)
    }
}

/// Variant representing type ID. Representing a variant of an enum.
#[derive(Copy, PartialOrd, Ord, Hash)]
#[derive_const(Clone, PartialEq, Eq)]
#[unstable(feature = "type_info", issue = "146922")]
#[lang = "VariantId"]
pub struct VariantId {
    base: TypeId,
    variant: usize,
}

#[unstable(feature = "type_info", issue = "146922")]
impl fmt::Debug for VariantId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Variant({:#034x}-{})", self.base.as_u128(), self.variant)
    }
}

impl VariantId {
    /// Returns the name of the variant.
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// enum Enum {
    ///     Unit,
    ///     Tuple(bool),
    ///     Struct { a: bool },
    /// }
    /// assert_eq!(
    ///     const { TypeId::of::<Enum>().variant(1).name() },
    ///     "Tuple",
    /// );
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn name(self) -> &'static str {
        intrinsics::reflection::type_id_variant_name(self.base, self.variant)
    }

    /// Returns the raw documentation attributes when given a `VariantId`.
    ///
    /// <div class="warning">
    /// Code consuming the documentation of a variant could break after small changes
    /// to the documentation (e.g., a spell check). Documentation changes aren't covered
    /// by SemVer and it's the consumer's responsibility to properly handle such changes.
    /// </div>
    ///
    /// ```
    /// #![feature(type_info)]
    /// # use std::any::TypeId;
    ///
    /// enum Area {
    ///   /// The area of a circle.
    ///   ///
    ///   /// # Formula
    ///   ///
    ///   /// `pi * r^2`
    ///   Circle(f32),
    ///   /// The area of a square.
    ///   ///
    ///   /// # Formula
    ///   ///
    ///   /// `r^2`
    ///   Square(f32),
    /// }
    ///
    /// /// Extract the first non-empty line after `# Formula`.
    /// /// Returns [`None`] if docs are missing or don't contain
    /// /// a `# Formula`.
    /// fn formula(docs: &[&'static str]) -> Option<&'static str> {
    ///     let mut lines = docs.iter().map(|s| s.trim()).filter(|s| !s.is_empty());
    ///     lines.find(|&line| line == "# Formula")?;
    ///     lines.next()
    /// }
    ///
    /// match formula(const { TypeId::of::<Area>().variant(1).docs() }) {
    ///     Some(formula) => println!("Formula: {formula}"),
    ///     None => println!("Missing formula"),
    /// }
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn docs(self) -> &'static [&'static str] {
        intrinsics::reflection::type_id_variant_docs(self.base, self.variant)
    }

    /// Returns whether this variant is marked with `#[non_exhaustive]`.
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn non_exhaustive(self) -> bool {
        intrinsics::reflection::type_id_variant_non_exhaustive(self.base, self.variant)
    }

    /// Given given a `VariantId` returns a list of attributes.
    /// Only the attributes of tools marked as `reflect` are returned, all other attributes are excluded.
    /// The attributes are in a string representation.
    ///
    /// ```
    /// #![feature(type_info)]
    /// #![feature(register_tool)]
    /// #![register_tool(foo(reflect))]
    /// # use std::any::TypeId;
    ///
    /// enum A {
    ///     #[foo::a(1, false)]
    ///     #[foo::bar=123]
    ///     VarA,
    ///     VarB,
    /// }
    ///
    /// assert_eq!(const { TypeId::of::<A>().variant(0).reflected_attrs() }, &["#[foo::a(1, false)]", "#[foo::bar = 123]"]);
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn reflected_attrs(self) -> &'static [&'static str] {
        intrinsics::reflection::type_id_variant_reflected_attrs(self.base, self.variant)
    }

    /// Returns the [`TypeId`] of the type this `VariantId` is a variant of.
    ///
    /// # Example
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// enum Enum {
    ///     Unit,
    ///     Tuple(bool),
    ///     Struct { a: bool },
    /// }
    /// let variant = const { TypeId::of::<Enum>().variant(1) };
    /// assert_eq!(
    ///     variant.type_id(),
    ///     const { TypeId::of::<Enum>() }
    /// );
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    pub const fn type_id(&self) -> TypeId {
        self.base
    }
}

/// Field representing type ID. Representing a field of a struct, tuple or enum variant.
#[derive(Copy, PartialOrd, Ord, Hash)]
#[derive_const(Clone, PartialEq, Eq)]
#[unstable(feature = "type_info", issue = "146922")]
pub struct FieldId {
    frt_type_id: TypeId,
}

#[unstable(feature = "type_info", issue = "146922")]
impl fmt::Debug for FieldId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FieldId({:#034x})", self.frt_type_id.as_u128())
    }
}

impl FieldId {
    /// Returns the `TypeId` of the actual field type.
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// struct Point {
    ///     pub x: u32,
    ///     pub y: u32,
    /// }
    /// assert_eq!(
    ///     const { TypeId::of::<Point>().field(0, 0).type_id() },
    ///     TypeId::of::<u32>()
    /// );
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn type_id(self) -> TypeId {
        intrinsics::reflection::type_id_field_representing_outer_type_id(self.frt_type_id)
    }

    /// Returns the name of the field.
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// struct Point {
    ///     pub x: u32,
    ///     pub y: u32,
    /// }
    /// assert_eq!(
    ///     const { TypeId::of::<Point>().field(0, 0).name() },
    ///     "x",
    /// );
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn name(self) -> &'static str {
        intrinsics::reflection::type_id_name(self.frt_type_id)
    }

    /// Returns the raw documentation attributes when given a `FieldId`.
    ///
    /// <div class="warning">
    /// Code consuming the documentation of a field could break after small changes
    /// to the documentation (e.g., a spell check). Documentation changes aren't covered
    /// by SemVer and it's the consumer's responsibility to properly handle such changes.
    /// </div>
    ///
    /// ```
    /// #![feature(type_info)]
    /// # use std::any::TypeId;
    ///
    /// union Area {
    ///   /// The area of a circle.
    ///   ///
    ///   /// # Formula
    ///   ///
    ///   /// `pi * r^2`
    ///   pub circle: f32,
    ///   /// The area of a square.
    ///   ///
    ///   /// # Formula
    ///   ///
    ///   /// `r^2`
    ///   pub square: f32,
    /// }
    ///
    /// /// Extract the first non-empty line after `# Formula`.
    /// /// Returns [`None`] if docs are missing or don't contain
    /// /// a `# Formula`.
    /// fn formula(docs: &[&'static str]) -> Option<&'static str> {
    ///     let mut lines = docs.iter().map(|s| s.trim()).filter(|s| !s.is_empty());
    ///     lines.find(|&line| line == "# Formula")?;
    ///     lines.next()
    /// }
    ///
    /// match formula(const { TypeId::of::<Area>().field(0, 1).docs() }) {
    ///     Some(formula) => println!("Formula: {formula}"),
    ///     None => println!("Missing formula"),
    /// }
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn docs(self) -> &'static [&'static str] {
        intrinsics::reflection::type_id_docs(self.frt_type_id)
    }

    /// Returns the offset of the field wrt to its containing type.
    ///
    /// ```
    /// #![feature(type_info)]
    /// use std::any::TypeId;
    ///
    /// #[repr(C)]
    /// struct Point {
    ///     pub x: u32,
    ///     pub y: u32,
    /// }
    /// assert_eq!(
    ///     const { TypeId::of::<Point>().field(0, 1).offset() },
    ///     4,
    /// );
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn offset(self) -> usize {
        intrinsics::reflection::type_id_field_representing_field_offset(self.frt_type_id)
    }

    /// Given given a `FieldId` returns a list of attributes.
    /// Only the attributes of tools marked as `reflect` are returned, all other attributes are excluded.
    /// The attributes are in a string representation.
    ///
    /// ```
    /// #![feature(type_info)]
    /// #![feature(register_tool)]
    /// #![register_tool(foo(reflect))]
    /// # use std::any::TypeId;
    ///
    /// struct A {
    ///     #[foo::a(1, false)]
    ///     #[foo::bar=123]
    ///     pub first: u8,
    /// }
    ///
    /// assert_eq!(const { TypeId::of::<A>().field(0, 0).reflected_attrs() }, &["#[foo::a(1, false)]", "#[foo::bar = 123]"]);
    /// ```
    #[unstable(feature = "type_info", issue = "146922")]
    #[rustc_const_unstable(feature = "type_info", issue = "146922")]
    #[rustc_comptime]
    pub fn reflected_attrs(self) -> &'static [&'static str] {
        intrinsics::reflection::type_id_reflected_attrs(self.frt_type_id)
    }
}
