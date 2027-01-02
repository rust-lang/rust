//! Utilities for comparing and ordering values.
//!
//! This module contains various tools for comparing and ordering values. In
//! summary:
//!
//! * [`PartialEq<Rhs>`] overloads the `==` and `!=` operators. In cases where
//!   `Rhs` (the right hand side's type) is `Self`, this trait corresponds to a
//!   partial equivalence relation.
//! * [`Eq`] indicates that the overloaded `==` operator corresponds to an
//!   equivalence relation.
//! * [`Ord`] and [`PartialOrd`] are traits that allow you to define total and
//!   partial orderings between values, respectively. Implementing them overloads
//!   the `<`, `<=`, `>`, and `>=` operators.
//! * [`Ordering`] is an enum returned by the main functions of [`Ord`] and
//!   [`PartialOrd`], and describes an ordering of two values (less, equal, or
//!   greater).
//! * [`Reverse`] is a struct that allows you to easily reverse an ordering.
//! * [`max`] and [`min`] are functions that build off of [`Ord`] and allow you
//!   to find the maximum or minimum of two values.
//!
//! For more details, see the respective documentation of each item in the list.
//!
//! [`max`]: Ord::max
//! [`min`]: Ord::min

#![stable(feature = "rust1", since = "1.0.0")]

mod bytewise;
mod clamp;
pub(crate) use bytewise::BytewiseEq;
#[unstable(feature = "clamp_bounds", issue = "147781")]
pub use clamp::ClampBounds;

use self::Ordering::*;
use crate::marker::{Destruct, PointeeSized};
use crate::ops::ControlFlow;

/// Trait for comparisons using the equality operator.
///
/// Implementing this trait for types provides the `==` and `!=` operators for
/// those types.
///
/// `x.eq(&y)` can also be written `x == y`, and `x.ne(&y)` can be written `x != y`.
/// We use the easier-to-read infix notation in the remainder of this documentation.
///
/// This trait allows for comparisons using the equality operator for types
/// that do not have a full equivalence relation. For example, in floating point
/// numbers `NaN != NaN`, so floating point types implement `PartialEq` but not
/// [`trait@Eq`]. Formally speaking, when `Rhs == Self`, this trait corresponds
/// to a [partial equivalence relation].
///
/// [partial equivalence relation]: https://en.wikipedia.org/wiki/Partial_equivalence_relation
///
/// # Requirements
///
/// ## Inverse
///
/// Given `A: PartialEq<B>`,<br>
/// `let a: A`,<br>
/// `let b: B`:
///
/// * **`a != b` if and only if `!(a == b)`**
///
/// The default implementation of `ne` provides this consistency and is almost
/// always sufficient. It should not be overridden unless you have demonstrated
/// that an alternative is equivalent and more performant.
///
/// ## Symmetry
///
/// Given `A: PartialEq<B>, B: PartialEq<A>`,<br>
/// `let a: A`,<br>
/// `let b: B`:
///
/// * **`a == b` implies `b == a`**
///
/// Note that the for any given `A: PartialEq<B>` impl, the symmetric `B: PartialEq<A>` impl
/// is not forced to exist, but these requirements apply whenever they do exist. In particular,
/// for any `A: PartialEq<A>` impl, this must be upheld.
///
/// ## Transitivity
///
/// Given `A: PartialEq<A>`,<br>
/// `let a: A`,<br>
/// `let b: A`,<br>
/// `let c: A`:
///
/// * **`a == b && b == c` implies `a == c`**
///
/// If this holds for the case of three arguments, it will similarly work for any number.
/// For example:
///
/// * **`a == b && b == c && c == d` implies `a == d`**
///
/// ### Across types
///
/// Note that transitivity for more than one type is *not guaranteed*.
///
/// In other words, given `A: PartialEq<B>, B: PartialEq<C>`,<br>
/// `let a: A`,<br>
/// `let b: B`,<br>
/// `let c: C`:
///
/// * **`a == b && b == c` *does not necessarily* imply `a == c`**
///
/// Note that types are *allowed* to be transitive in this method, but it is not strictly required.
///
/// ### Between borrows
///
/// The above requirement changes if there is a [`Borrow`] relation between types.
///
/// Given `A: PartialEq<B>, B: PartialEq<C>, A: PartialEq<C>`<br>
/// and `A: Borrow<D>, B: Borrow<D>, C: Borrow<D>`,<br>
/// and `D: PartialEq<D>`,<br>
/// `let a: A`,<br>
/// `let b: B`,<br>
/// `let c: C`:
///
/// * **`a == b && b == c` *does* imply `a == c`**
/// * In the above, any value can be replaced with its [`borrow`]ed version
///   without changing the result, assuming `PartialEq` is still implemented for the resulting
///   combination of operands.
///
/// Note that this means that implementing [`Borrow`] is a potentially breaking change. See the
/// documentation for [`Borrow`](crate::borrow::Borrow#compatibility-hazards) for more details.
///
/// # Safety
///
/// Violating the requirements of this trait is a *logic error*.
/// The behavior resulting from a logic error is not specified,
/// but users of the trait must ensure that such logic errors *do not* result in undefined behavior.
/// This means that `unsafe` code *must not* rely on the correctness of these methods.
///
/// # Other traits
///
/// If [`PartialOrd`] or [`Ord`] is also implemented for `Self` and `Rhs`, their methods must also
/// be consistent with `PartialEq`. It's easy to accidentally make them disagree by deriving some of
/// the traits and manually implementing others.
///
/// See the documentation for these traits for their specific requirements.
///
/// # Derivable
///
/// This trait can be used with `#[derive]`. When `derive`d on structs, two
/// instances are equal if all fields are equal, and not equal if any fields
/// are not equal. When `derive`d on enums, two instances are equal if they
/// are the same variant and all fields are equal.
///
/// # Examples
///
/// ## How can I implement `PartialEq`?
///
/// An example implementation for a domain in which two books are considered
/// the same book if their ISBN matches, even if the formats differ:
///
/// ```
/// enum BookFormat {
///     Paperback,
///     Hardback,
///     Ebook,
/// }
///
/// struct Book {
///     isbn: i32,
///     format: BookFormat,
/// }
///
/// impl PartialEq for Book {
///     fn eq(&self, other: &Self) -> bool {
///         self.isbn == other.isbn
///     }
/// }
///
/// let b1 = Book { isbn: 3, format: BookFormat::Paperback };
/// let b2 = Book { isbn: 3, format: BookFormat::Ebook };
/// let b3 = Book { isbn: 10, format: BookFormat::Paperback };
///
/// assert!(b1 == b2);
/// assert!(b1 != b3);
/// ```
///
/// ## How can I compare two different types?
///
/// The type you can compare with is controlled by `PartialEq`'s type parameter.
/// For example, let's tweak our previous code a bit:
///
/// ```
/// // The derive implements <BookFormat> == <BookFormat> comparisons
/// #[derive(PartialEq)]
/// enum BookFormat {
///     Paperback,
///     Hardback,
///     Ebook,
/// }
///
/// struct Book {
///     isbn: i32,
///     format: BookFormat,
/// }
///
/// // Implement <Book> == <BookFormat> comparisons
/// impl PartialEq<BookFormat> for Book {
///     fn eq(&self, other: &BookFormat) -> bool {
///         self.format == *other
///     }
/// }
///
/// // Implement <BookFormat> == <Book> comparisons
/// impl PartialEq<Book> for BookFormat {
///     fn eq(&self, other: &Book) -> bool {
///         *self == other.format
///     }
/// }
///
/// let b1 = Book { isbn: 3, format: BookFormat::Paperback };
///
/// assert!(b1 == BookFormat::Paperback);
/// assert!(BookFormat::Ebook != b1);
/// ```
///
/// By changing `impl PartialEq for Book` to `impl PartialEq<BookFormat> for Book`,
/// we allow `BookFormat`s to be compared with `Book`s.
///
/// ```should_panic
/// #[derive(PartialEq)]
/// enum BookFormat {
///     Paperback,
///     Hardback,
///     Ebook,
/// }
///
/// #[derive(PartialEq)]
/// struct Book {
///     isbn: i32,
///     format: BookFormat,
/// }
///
/// impl PartialEq<BookFormat> for Book {
///     fn eq(&self, other: &BookFormat) -> bool {
///         self.format == *other
///     }
/// }
///
/// impl PartialEq<Book> for BookFormat {
///     fn eq(&self, other: &Book) -> bool {
///         *self == other.format
///     }
/// }
///
/// fn main() {
///     let b1 = Book { isbn: 1, format: BookFormat::Paperback };
///     let b2 = Book { isbn: 2, format: BookFormat::Paperback };
///
///     assert!(b1 == BookFormat::Paperback);
///     assert!(BookFormat::Paperback == b2);
///
///     // Note: transitivity across types isn't guaranteed!
///     assert!(b1 == b2); // <-- PANICS
/// }
/// ```
///
/// ## Using `PartialEq`
///
/// ```
/// let x: u32 = 0;
/// let y: u32 = 1;
///
/// assert_eq!(x == y, false);
/// assert_eq!(x.eq(&y), false);
/// assert_eq!(x != y, true);
/// assert_eq!(x.ne(&y), true);
/// ```
///
/// [`eq`]: PartialEq::eq
/// [`ne`]: PartialEq::ne
/// [`Borrow`]: crate::borrow::Borrow
/// [`borrow`]: crate::borrow::Borrow::borrow
#[lang = "partial_eq"]
#[stable(feature = "rust1", since = "1.0.0")]
#[doc(alias = "==")]
#[doc(alias = "!=")]
#[diagnostic::on_unimplemented(
    message = "can't compare `{Self}` with `{Rhs}`",
    label = "no implementation for `{Self} == {Rhs}`"
)]
#[rustc_diagnostic_item = "PartialEq"]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const trait PartialEq<Rhs: PointeeSized = Self>: PointeeSized {
    /// Equality operator `==`.
    ///
    /// Implementation of the "is equal to" operator `==`:
    /// tests whether its arguments are equal.
    #[must_use]
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_diagnostic_item = "cmp_partialeq_eq"]
    fn eq(&self, other: &Rhs) -> bool;

    /// Inequality operator `!=`.
    ///
    /// Implementation of the "is not equal to" or "is different from" operator `!=`:
    /// tests whether its arguments are different.
    ///
    /// # Default implementation
    /// The default implementation of the inequality operator simply calls
    /// the implementation of the equality operator and negates the result.
    ///
    /// This default shouldn't be overridden without good reason,
    /// such as when forwarding to another PartialEq implementation.
    #[inline]
    #[must_use]
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_diagnostic_item = "cmp_partialeq_ne"]
    fn ne(&self, other: &Rhs) -> bool {
        !self.eq(other)
    }
}

/// Derive macro generating an impl of the trait [`PartialEq`].
/// The behavior of this macro is described in detail [here](PartialEq#derivable).
#[rustc_builtin_macro]
#[stable(feature = "builtin_macro_prelude", since = "1.38.0")]
#[allow_internal_unstable(core_intrinsics, structural_match)]
pub macro PartialEq($item:item) {
    /* compiler built-in */
}

/// Trait for comparisons corresponding to [equivalence relations].
///
/// [equivalence relations]: https://en.wikipedia.org/wiki/Equivalence_relation
///
/// The primary difference to [`PartialEq`] is the additional requirement for reflexivity.
/// In other words, on top of the [requirements for `PartialEq`][PartialEq#requirements], you must
/// guarantee that for all `a`:
///
/// * **`a == a`**
///
/// This property cannot be checked by the compiler, and therefore `Eq` is a trait without methods.
///
/// Notably, floating-point types such as [`f32`] and [`f64`] implement [`PartialEq`] but do not
/// implement `Eq` because NaN does not satisfy this reflexivity requirement.
///
/// # Safety
///
/// Violating this property is a *logic error*. The behavior resulting from a logic error is not
/// specified, but users of the trait must ensure that such logic errors *do not* result in
/// undefined behavior. This means that `unsafe` code *must not* rely on the correctness of these
/// methods.
///
/// # Derivable
///
/// This trait can be used with `#[derive]`. When `derive`d, because `Eq` has no extra methods, it
/// is only informing the compiler that this is an equivalence relation rather than a partial
/// equivalence relation. Note that the `derive` strategy requires all fields are `Eq`, which isn't
/// always desired.
///
/// # Examples
///
/// ## How can I implement `Eq`?
///
/// If you cannot use the `derive` strategy, specify that your type implements `Eq`, which has no
/// extra methods:
///
/// ```
/// enum BookFormat {
///     Paperback,
///     Hardback,
///     Ebook,
/// }
///
/// struct Book {
///     isbn: i32,
///     format: BookFormat,
/// }
///
/// impl PartialEq for Book {
///     fn eq(&self, other: &Self) -> bool {
///         self.isbn == other.isbn
///     }
/// }
///
/// impl Eq for Book {}
/// ```
#[doc(alias = "==")]
#[doc(alias = "!=")]
#[stable(feature = "rust1", since = "1.0.0")]
#[lang = "eq"]
#[rustc_diagnostic_item = "Eq"]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const trait Eq: [const] PartialEq<Self> + PointeeSized {
    // This method was used solely by `#[derive(Eq)]` to assert that every component of a
    // type implements `Eq` itself.
    //
    // This should never be implemented by hand.
    #[doc(hidden)]
    #[coverage(off)]
    #[inline]
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_diagnostic_item = "assert_receiver_is_total_eq"]
    #[deprecated(since = "1.95.0", note = "implementation detail of `#[derive(Eq)]`")]
    fn assert_receiver_is_total_eq(&self) {}

    // FIXME (#152504): this method is used solely by `#[derive(Eq)]` to assert that
    // every component of a type implements `Eq` itself. It will be removed again soon.
    #[doc(hidden)]
    #[coverage(off)]
    #[unstable(feature = "derive_eq_internals", issue = "none")]
    fn assert_fields_are_eq(&self) {}
}

/// Derive macro generating an impl of the trait [`Eq`].
/// The behavior of this macro is described in detail [here](Eq#derivable).
#[rustc_builtin_macro]
#[stable(feature = "builtin_macro_prelude", since = "1.38.0")]
#[allow_internal_unstable(core_intrinsics, derive_eq_internals, structural_match)]
#[allow_internal_unstable(coverage_attribute)]
pub macro Eq($item:item) {
    /* compiler built-in */
}

// FIXME: this struct is used solely by #[derive] to
// assert that every component of a type implements Eq.
//
// This struct should never appear in user code.
#[doc(hidden)]
#[allow(missing_debug_implementations)]
#[unstable(
    feature = "derive_eq_internals",
    reason = "deriving hack, should not be public",
    issue = "none"
)]
pub struct AssertParamIsEq<T: Eq + PointeeSized> {
    _field: crate::marker::PhantomData<T>,
}

/// An `Ordering` is the result of a comparison between two values.
///
/// # Examples
///
/// ```
/// use std::cmp::Ordering;
///
/// assert_eq!(1.cmp(&2), Ordering::Less);
///
/// assert_eq!(1.cmp(&1), Ordering::Equal);
///
/// assert_eq!(2.cmp(&1), Ordering::Greater);
/// ```
#[derive(Copy, Debug, Hash)]
#[derive_const(Clone, Eq, PartialOrd, Ord, PartialEq)]
#[stable(feature = "rust1", since = "1.0.0")]
// This is a lang item only so that `BinOp::Cmp` in MIR can return it.
// It has no special behavior, but does require that the three variants
// `Less`/`Equal`/`Greater` remain `-1_i8`/`0_i8`/`+1_i8` respectively.
#[lang = "Ordering"]
#[repr(i8)]
pub enum Ordering {
    /// An ordering where a compared value is less than another.
    #[stable(feature = "rust1", since = "1.0.0")]
    Less = -1,
    /// An ordering where a compared value is equal to another.
    #[stable(feature = "rust1", since = "1.0.0")]
    Equal = 0,
    /// An ordering where a compared value is greater than another.
    #[stable(feature = "rust1", since = "1.0.0")]
    Greater = 1,
}

impl Ordering {
    #[inline]
    const fn as_raw(self) -> i8 {
        // FIXME(const-hack): just use `PartialOrd` against `Equal` once that's const
        crate::intrinsics::discriminant_value(&self)
    }

    /// Returns `true` if the ordering is the `Equal` variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// assert_eq!(Ordering::Less.is_eq(), false);
    /// assert_eq!(Ordering::Equal.is_eq(), true);
    /// assert_eq!(Ordering::Greater.is_eq(), false);
    /// ```
    #[inline]
    #[must_use]
    #[rustc_const_stable(feature = "ordering_helpers", since = "1.53.0")]
    #[stable(feature = "ordering_helpers", since = "1.53.0")]
    pub const fn is_eq(self) -> bool {
        // All the `is_*` methods are implemented as comparisons against zero
        // to follow how clang's libcxx implements their equivalents in
        // <https://github.com/llvm/llvm-project/blob/60486292b79885b7800b082754153202bef5b1f0/libcxx/include/__compare/is_eq.h#L23-L28>

        self.as_raw() == 0
    }

    /// Returns `true` if the ordering is not the `Equal` variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// assert_eq!(Ordering::Less.is_ne(), true);
    /// assert_eq!(Ordering::Equal.is_ne(), false);
    /// assert_eq!(Ordering::Greater.is_ne(), true);
    /// ```
    #[inline]
    #[must_use]
    #[rustc_const_stable(feature = "ordering_helpers", since = "1.53.0")]
    #[stable(feature = "ordering_helpers", since = "1.53.0")]
    pub const fn is_ne(self) -> bool {
        self.as_raw() != 0
    }

    /// Returns `true` if the ordering is the `Less` variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// assert_eq!(Ordering::Less.is_lt(), true);
    /// assert_eq!(Ordering::Equal.is_lt(), false);
    /// assert_eq!(Ordering::Greater.is_lt(), false);
    /// ```
    #[inline]
    #[must_use]
    #[rustc_const_stable(feature = "ordering_helpers", since = "1.53.0")]
    #[stable(feature = "ordering_helpers", since = "1.53.0")]
    pub const fn is_lt(self) -> bool {
        self.as_raw() < 0
    }

    /// Returns `true` if the ordering is the `Greater` variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// assert_eq!(Ordering::Less.is_gt(), false);
    /// assert_eq!(Ordering::Equal.is_gt(), false);
    /// assert_eq!(Ordering::Greater.is_gt(), true);
    /// ```
    #[inline]
    #[must_use]
    #[rustc_const_stable(feature = "ordering_helpers", since = "1.53.0")]
    #[stable(feature = "ordering_helpers", since = "1.53.0")]
    pub const fn is_gt(self) -> bool {
        self.as_raw() > 0
    }

    /// Returns `true` if the ordering is either the `Less` or `Equal` variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// assert_eq!(Ordering::Less.is_le(), true);
    /// assert_eq!(Ordering::Equal.is_le(), true);
    /// assert_eq!(Ordering::Greater.is_le(), false);
    /// ```
    #[inline]
    #[must_use]
    #[rustc_const_stable(feature = "ordering_helpers", since = "1.53.0")]
    #[stable(feature = "ordering_helpers", since = "1.53.0")]
    pub const fn is_le(self) -> bool {
        self.as_raw() <= 0
    }

    /// Returns `true` if the ordering is either the `Greater` or `Equal` variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// assert_eq!(Ordering::Less.is_ge(), false);
    /// assert_eq!(Ordering::Equal.is_ge(), true);
    /// assert_eq!(Ordering::Greater.is_ge(), true);
    /// ```
    #[inline]
    #[must_use]
    #[rustc_const_stable(feature = "ordering_helpers", since = "1.53.0")]
    #[stable(feature = "ordering_helpers", since = "1.53.0")]
    pub const fn is_ge(self) -> bool {
        self.as_raw() >= 0
    }

    /// Reverses the `Ordering`.
    ///
    /// * `Less` becomes `Greater`.
    /// * `Greater` becomes `Less`.
    /// * `Equal` becomes `Equal`.
    ///
    /// # Examples
    ///
    /// Basic behavior:
    ///
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// assert_eq!(Ordering::Less.reverse(), Ordering::Greater);
    /// assert_eq!(Ordering::Equal.reverse(), Ordering::Equal);
    /// assert_eq!(Ordering::Greater.reverse(), Ordering::Less);
    /// ```
    ///
    /// This method can be used to reverse a comparison:
    ///
    /// ```
    /// let data: &mut [_] = &mut [2, 10, 5, 8];
    ///
    /// // sort the array from largest to smallest.
    /// data.sort_by(|a, b| a.cmp(b).reverse());
    ///
    /// let b: &mut [_] = &mut [10, 8, 5, 2];
    /// assert!(data == b);
    /// ```
    #[inline]
    #[must_use]
    #[rustc_const_stable(feature = "const_ordering", since = "1.48.0")]
    #[stable(feature = "rust1", since = "1.0.0")]
    pub const fn reverse(self) -> Ordering {
        match self {
            Less => Greater,
            Equal => Equal,
            Greater => Less,
        }
    }

    /// Chains two orderings.
    ///
    /// Returns `self` when it's not `Equal`. Otherwise returns `other`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// let result = Ordering::Equal.then(Ordering::Less);
    /// assert_eq!(result, Ordering::Less);
    ///
    /// let result = Ordering::Less.then(Ordering::Equal);
    /// assert_eq!(result, Ordering::Less);
    ///
    /// let result = Ordering::Less.then(Ordering::Greater);
    /// assert_eq!(result, Ordering::Less);
    ///
    /// let result = Ordering::Equal.then(Ordering::Equal);
    /// assert_eq!(result, Ordering::Equal);
    ///
    /// let x: (i64, i64, i64) = (1, 2, 7);
    /// let y: (i64, i64, i64) = (1, 5, 3);
    /// let result = x.0.cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2));
    ///
    /// assert_eq!(result, Ordering::Less);
    /// ```
    #[inline]
    #[must_use]
    #[rustc_const_stable(feature = "const_ordering", since = "1.48.0")]
    #[stable(feature = "ordering_chaining", since = "1.17.0")]
    pub const fn then(self, other: Ordering) -> Ordering {
        match self {
            Equal => other,
            _ => self,
        }
    }

    /// Chains the ordering with the given function.
    ///
    /// Returns `self` when it's not `Equal`. Otherwise calls `f` and returns
    /// the result.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// let result = Ordering::Equal.then_with(|| Ordering::Less);
    /// assert_eq!(result, Ordering::Less);
    ///
    /// let result = Ordering::Less.then_with(|| Ordering::Equal);
    /// assert_eq!(result, Ordering::Less);
    ///
    /// let result = Ordering::Less.then_with(|| Ordering::Greater);
    /// assert_eq!(result, Ordering::Less);
    ///
    /// let result = Ordering::Equal.then_with(|| Ordering::Equal);
    /// assert_eq!(result, Ordering::Equal);
    ///
    /// let x: (i64, i64, i64) = (1, 2, 7);
    /// let y: (i64, i64, i64) = (1, 5, 3);
    /// let result = x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)).then_with(|| x.2.cmp(&y.2));
    ///
    /// assert_eq!(result, Ordering::Less);
    /// ```
    #[inline]
    #[must_use]
    #[stable(feature = "ordering_chaining", since = "1.17.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    pub const fn then_with<F>(self, f: F) -> Ordering
    where
        F: [const] FnOnce() -> Ordering + [const] Destruct,
    {
        match self {
            Equal => f(),
            _ => self,
        }
    }
}

/// A helper struct for reverse ordering.
///
/// This struct is a helper to be used with functions like [`Vec::sort_by_key`] and
/// can be used to reverse order a part of a key.
///
/// [`Vec::sort_by_key`]: ../../std/vec/struct.Vec.html#method.sort_by_key
///
/// # Examples
///
/// ```
/// use std::cmp::Reverse;
///
/// let mut v = vec![1, 2, 3, 4, 5, 6];
/// v.sort_by_key(|&num| (num > 3, Reverse(num)));
/// assert_eq!(v, vec![3, 2, 1, 6, 5, 4]);
/// ```
#[derive(Copy, Debug, Hash)]
#[derive_const(PartialEq, Eq, Default)]
#[stable(feature = "reverse_cmp_key", since = "1.19.0")]
#[repr(transparent)]
pub struct Reverse<T>(#[stable(feature = "reverse_cmp_key", since = "1.19.0")] pub T);

#[stable(feature = "reverse_cmp_key", since = "1.19.0")]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
const impl<T: [const] PartialOrd> PartialOrd for Reverse<T> {
    #[inline]
    fn partial_cmp(&self, other: &Reverse<T>) -> Option<Ordering> {
        other.0.partial_cmp(&self.0)
    }

    #[inline]
    fn lt(&self, other: &Self) -> bool {
        other.0 < self.0
    }
    #[inline]
    fn le(&self, other: &Self) -> bool {
        other.0 <= self.0
    }
    #[inline]
    fn gt(&self, other: &Self) -> bool {
        other.0 > self.0
    }
    #[inline]
    fn ge(&self, other: &Self) -> bool {
        other.0 >= self.0
    }
}

#[stable(feature = "reverse_cmp_key", since = "1.19.0")]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
const impl<T: [const] Ord> Ord for Reverse<T> {
    #[inline]
    fn cmp(&self, other: &Reverse<T>) -> Ordering {
        other.0.cmp(&self.0)
    }
}

#[stable(feature = "reverse_cmp_key", since = "1.19.0")]
impl<T: Clone> Clone for Reverse<T> {
    #[inline]
    fn clone(&self) -> Reverse<T> {
        Reverse(self.0.clone())
    }

    #[inline]
    fn clone_from(&mut self, source: &Self) {
        self.0.clone_from(&source.0)
    }
}

/// A pair where ordering and equality work on only the `key`, ignoring the `value`.
///
/// Used to implement `Iterator::min_by_key` as `map`+`min`, for example.
#[derive(Debug, Copy, Clone)]
pub(crate) struct KeyAndValue<K, V> {
    pub key: K,
    pub value: V,
}
impl<K: PartialEq, V> PartialEq for KeyAndValue<K, V> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
    #[inline]
    fn ne(&self, other: &Self) -> bool {
        self.key != other.key
    }
}
impl<K: Eq, V> Eq for KeyAndValue<K, V> {}
impl<K: PartialOrd, V> PartialOrd for KeyAndValue<K, V> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        PartialOrd::partial_cmp(&self.key, &other.key)
    }
    #[inline]
    fn lt(&self, other: &Self) -> bool {
        self.key < other.key
    }
    #[inline]
    fn le(&self, other: &Self) -> bool {
        self.key <= other.key
    }
    #[inline]
    fn gt(&self, other: &Self) -> bool {
        self.key > other.key
    }
    #[inline]
    fn ge(&self, other: &Self) -> bool {
        self.key >= other.key
    }
}
impl<K: Ord, V> Ord for KeyAndValue<K, V> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        Ord::cmp(&self.key, &other.key)
    }
}

/// Trait for types that form a [total order].
///
/// [total order]: https://en.wikipedia.org/wiki/Total_order
///
/// The primary difference to [`PartialOrd`] is the omission of `None` as a valid value for `cmp`.
/// In other words, on top of the [requirements for `PartialOrd`][PartialEq#requirements]
/// and [`Eq`], you must guarantee that for all `a`, `b`:
///
/// * **`partial_cmp(&a, &b) == Some(cmp(&a, &b))`**
///
/// Additionally, this implies that unlike [`PartialOrd`], where zero of the following can hold,
/// [`Ord`] ensures that exactly one of the following is true:
///
/// * `a < b`
/// * `a == b`
/// * `a > b`
///
/// `Ord` also offers other methods with their own invariants that must be based upon the ordering
/// defined by `cmp`. The default implementations will follow the definition correctly, but
/// you should be careful when overriding them to follow their requirements carefully.
///
/// # Safety
///
/// Violating these requirements is a logic error. The behavior resulting from a logic error is not
/// specified, but users of the trait must ensure that such logic errors do *not* result in
/// undefined behavior. This means that `unsafe` code **must not** rely on the correctness of these
/// methods.
///
/// # Derivable
///
/// This trait can be used with `#[derive]`, and its implementation will be identical to the one for
/// [deriving `PartialOrd`][PartialOrd#derivable], only using `cmp` instead of `partial_cmp`.
///
/// # Examples
///
/// ## How can I implement `Ord`?
///
/// `Ord` requires that the type also be [`PartialOrd`], [`PartialEq`], and [`Eq`].
///
/// Because `Ord` implies a stronger ordering relationship than [`PartialOrd`], and both `Ord` and
/// [`PartialOrd`] must agree, you must choose how to implement `Ord` **first**. You can choose to
/// derive it, or implement it manually. If you derive it, you should derive all four traits. If you
/// implement it manually, you should manually implement all four traits, based on the
/// implementation of `Ord`.
///
/// Here's an example where you want to define the `Character` comparison by `health` and
/// `experience` only, disregarding the field `mana`:
///
/// ```
/// use std::cmp::Ordering;
///
/// struct Character {
///     health: u32,
///     experience: u32,
///     mana: f32,
/// }
///
/// impl Ord for Character {
///     fn cmp(&self, other: &Self) -> Ordering {
///         self.experience
///             .cmp(&other.experience)
///             .then(self.health.cmp(&other.health))
///     }
/// }
///
/// impl PartialOrd for Character {
///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
///         Some(self.cmp(other))
///     }
/// }
///
/// impl PartialEq for Character {
///     fn eq(&self, other: &Self) -> bool {
///         self.health == other.health && self.experience == other.experience
///     }
/// }
///
/// impl Eq for Character {}
/// ```
///
/// If all you need is to `slice::sort` a type by a field value, it can be simpler to use
/// `slice::sort_by_key`.
///
/// ## Examples of incorrect `Ord` implementations
///
/// ```
/// use std::cmp::Ordering;
///
/// #[derive(Debug)]
/// struct Character {
///     health: f32,
/// }
///
/// impl Ord for Character {
///     fn cmp(&self, other: &Self) -> std::cmp::Ordering {
///         if self.health < other.health {
///             Ordering::Less
///         } else if self.health > other.health {
///             Ordering::Greater
///         } else {
///             Ordering::Equal
///         }
///     }
/// }
///
/// impl PartialOrd for Character {
///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
///         Some(self.cmp(other))
///     }
/// }
///
/// impl PartialEq for Character {
///     fn eq(&self, other: &Self) -> bool {
///         self.health == other.health
///     }
/// }
///
/// impl Eq for Character {}
///
/// let a = Character { health: 4.5 };
/// let b = Character { health: f32::NAN };
///
/// // Mistake: floating-point values do not form a total order and using the built-in comparison
/// // operands to implement `Ord` irregardless of that reality does not change it. Use
/// // `f32::total_cmp` if you need a total order for floating-point values.
///
/// // Reflexivity requirement of `Ord` is not given.
/// assert!(a == a);
/// assert!(b != b);
///
/// // Antisymmetry requirement of `Ord` is not given. Only one of a < c and c < a is allowed to be
/// // true, not both or neither.
/// assert_eq!((a < b) as u8 + (b < a) as u8, 0);
/// ```
///
/// ```
/// use std::cmp::Ordering;
///
/// #[derive(Debug)]
/// struct Character {
///     health: u32,
///     experience: u32,
/// }
///
/// impl PartialOrd for Character {
///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
///         Some(self.cmp(other))
///     }
/// }
///
/// impl Ord for Character {
///     fn cmp(&self, other: &Self) -> std::cmp::Ordering {
///         if self.health < 50 {
///             self.health.cmp(&other.health)
///         } else {
///             self.experience.cmp(&other.experience)
///         }
///     }
/// }
///
/// // For performance reasons implementing `PartialEq` this way is not the idiomatic way, but it
/// // ensures consistent behavior between `PartialEq`, `PartialOrd` and `Ord` in this example.
/// impl PartialEq for Character {
///     fn eq(&self, other: &Self) -> bool {
///         self.cmp(other) == Ordering::Equal
///     }
/// }
///
/// impl Eq for Character {}
///
/// let a = Character {
///     health: 3,
///     experience: 5,
/// };
/// let b = Character {
///     health: 10,
///     experience: 77,
/// };
/// let c = Character {
///     health: 143,
///     experience: 2,
/// };
///
/// // Mistake: The implementation of `Ord` compares different fields depending on the value of
/// // `self.health`, the resulting order is not total.
///
/// // Transitivity requirement of `Ord` is not given. If a is smaller than b and b is smaller than
/// // c, by transitive property a must also be smaller than c.
/// assert!(a < b && b < c && c < a);
///
/// // Antisymmetry requirement of `Ord` is not given. Only one of a < c and c < a is allowed to be
/// // true, not both or neither.
/// assert_eq!((a < c) as u8 + (c < a) as u8, 2);
/// ```
///
/// The documentation of [`PartialOrd`] contains further examples, for example it's wrong for
/// [`PartialOrd`] and [`PartialEq`] to disagree.
///
/// [`cmp`]: Ord::cmp
#[doc(alias = "<")]
#[doc(alias = ">")]
#[doc(alias = "<=")]
#[doc(alias = ">=")]
#[stable(feature = "rust1", since = "1.0.0")]
#[rustc_diagnostic_item = "Ord"]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const trait Ord: [const] Eq + [const] PartialOrd<Self> + PointeeSized {
    /// This method returns an [`Ordering`] between `self` and `other`.
    ///
    /// By convention, `self.cmp(&other)` returns the ordering matching the expression
    /// `self <operator> other` if true.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// assert_eq!(5.cmp(&10), Ordering::Less);
    /// assert_eq!(10.cmp(&5), Ordering::Greater);
    /// assert_eq!(5.cmp(&5), Ordering::Equal);
    /// ```
    #[must_use]
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_diagnostic_item = "ord_cmp_method"]
    fn cmp(&self, other: &Self) -> Ordering;

    /// Compares and returns the maximum of two values.
    ///
    /// Returns the second argument if the comparison determines them to be equal.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(1.max(2), 2);
    /// assert_eq!(2.max(2), 2);
    /// ```
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// #[derive(Eq)]
    /// struct Equal(&'static str);
    ///
    /// impl PartialEq for Equal {
    ///     fn eq(&self, other: &Self) -> bool { true }
    /// }
    /// impl PartialOrd for Equal {
    ///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(Ordering::Equal) }
    /// }
    /// impl Ord for Equal {
    ///     fn cmp(&self, other: &Self) -> Ordering { Ordering::Equal }
    /// }
    ///
    /// assert_eq!(Equal("self").max(Equal("other")).0, "other");
    /// ```
    #[stable(feature = "ord_max_min", since = "1.21.0")]
    #[inline]
    #[must_use]
    #[rustc_diagnostic_item = "cmp_ord_max"]
    fn max(self, other: Self) -> Self
    where
        Self: Sized + [const] Destruct,
    {
        if other < self { self } else { other }
    }

    /// Compares and returns the minimum of two values.
    ///
    /// Returns the first argument if the comparison determines them to be equal.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(1.min(2), 1);
    /// assert_eq!(2.min(2), 2);
    /// ```
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// #[derive(Eq)]
    /// struct Equal(&'static str);
    ///
    /// impl PartialEq for Equal {
    ///     fn eq(&self, other: &Self) -> bool { true }
    /// }
    /// impl PartialOrd for Equal {
    ///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(Ordering::Equal) }
    /// }
    /// impl Ord for Equal {
    ///     fn cmp(&self, other: &Self) -> Ordering { Ordering::Equal }
    /// }
    ///
    /// assert_eq!(Equal("self").min(Equal("other")).0, "self");
    /// ```
    #[stable(feature = "ord_max_min", since = "1.21.0")]
    #[inline]
    #[must_use]
    #[rustc_diagnostic_item = "cmp_ord_min"]
    fn min(self, other: Self) -> Self
    where
        Self: Sized + [const] Destruct,
    {
        if other < self { other } else { self }
    }

    /// Restrict a value to a certain interval.
    ///
    /// Returns `max` if `self` is greater than `max`, and `min` if `self` is
    /// less than `min`. Otherwise this returns `self`.
    ///
    /// # Panics
    ///
    /// Panics if `min > max`.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!((-3).clamp(-2, 1), -2);
    /// assert_eq!(0.clamp(-2, 1), 0);
    /// assert_eq!(2.clamp(-2, 1), 1);
    /// ```
    #[must_use]
    #[inline]
    #[stable(feature = "clamp", since = "1.50.0")]
    fn clamp(self, min: Self, max: Self) -> Self
    where
        Self: Sized + [const] Destruct,
    {
        assert!(min <= max);
        if self < min {
            min
        } else if self > max {
            max
        } else {
            self
        }
    }

    /// Restrict a value to a certain range.
    ///
    /// This is equal to `max`, `min`, or `clamp`, depending on whether the range is `min..`,
    /// `..=max`, or `min..=max`, respectively. Exclusive ranges are not permitted.
    ///
    /// # Panics
    ///
    /// Panics on `min..=max` if `min > max`.
    ///
    /// # Examples
    ///
    /// ```
    /// #![feature(clamp_to)]
    /// assert_eq!((-3).clamp_to(-2..=1), -2);
    /// assert_eq!(0.clamp_to(-2..=1), 0);
    /// assert_eq!(2.clamp_to(..=1), 1);
    /// assert_eq!(5.clamp_to(7..), 7);
    /// ```
    #[must_use]
    #[inline]
    #[unstable(feature = "clamp_to", issue = "147781")]
    fn clamp_to<R>(self, range: R) -> Self
    where
        Self: Sized + [const] Destruct,
        R: [const] ClampBounds<Self>,
    {
        range.clamp(self)
    }
}

/// Derive macro generating an impl of the trait [`Ord`].
/// The behavior of this macro is described in detail [here](Ord#derivable).
#[rustc_builtin_macro]
#[stable(feature = "builtin_macro_prelude", since = "1.38.0")]
#[allow_internal_unstable(core_intrinsics)]
pub macro Ord($item:item) {
    /* compiler built-in */
}

/// Trait for comparisons using the `<`, `<=`, `>=`, and `>` operators.
///
/// Implementing this trait for types provides the `<`, `<=`, `>`, and `>=` operators for those
/// types. Because this trait depends on [`PartialEq`], such types can also use `==` and `!=` as
/// well.
///
/// `x.lt(&y)`, `x.le(&y)`, `x.ge(&y)`, and `x.gt(&y)` can be written as `x < y`, `x <= y`,
/// `x >= y`, and `x > y` respectively. We use the easier-to-read infix notation in the remainder
/// of the documentation.
///
/// **Note for implementors**: this trait should only contain the comparison logic for a type
/// *if one plans on only implementing `PartialOrd` but not [`Ord`]*. Otherwise, the comparison
/// logic should be in [`Ord`] and this trait implemented with `Some(self.cmp(other))`. See the
/// later sections for details.
///
/// # Requirements
///
/// Implicitly, implementors of this trait must follow the
/// [requirements for `PartialEq`][PartialEq#requirements].
///
/// ## Weak operations (`<=`, `>=`)
///
/// Given `A: PartialEq<B>`,<br>
/// `let a: A`,<br>
/// `let b: B`:
///
/// * **`a <= b` if and only if `a < b || a == b`**
/// * **`a >= b` if and only if `a > b || a == b`**
///
/// The default implementations of `le` and `ge` provide this consistency and are almost always
/// sufficient. They should not be overridden unless you have demonstrated that an alternative is
/// equivalent and more performant.
///
/// ## Strict operations (`<`, `==`, `>`)
///
/// Given `A: PartialOrd<B>`,<br>
/// `let a: A`,<br>
/// `let b: B`:
///
/// * **`a < b` if and only if `partial_cmp(&a, &b) == Some(Less)`**
/// * **`a == b` if and only if `partial_cmp(&a, &b) == Some(Equal)`**
/// * **`a > b` if and only if `partial_cmp(&a, &b) == Some(Greater)`**
///
/// The implementations of `lt`, `gt`, and `eq` should be consistent with this. In particular,
/// since `eq` must be separately implemented for `PartialEq`, you must ensure this consistency.
///
/// The default implementations of `lt` and `gt` provide this consistency and are almost always
/// sufficient. They should not be overridden unless you have demonstrated that an alternative is
/// equivalent and more performant.
///
/// ## Duality (`<`, `<=`, `>=`, `>`)
///
/// Given `A: PartialOrd<B>, B: PartialOrd<A>`,<br>
/// `let a: A`,<br>
/// `let b: B`:
///
/// * **`a < b` if and only if `b > a`**
///
/// Note that the for any given `A: PartialOrd<B>` impl, the symmetric `B: PartialOrd<A>` impl
/// is not forced to exist, but these requirements apply whenever they do exist. In particular, for
/// any `A: PartialOrd<A>`, this must be upheld.
///
/// ## Transitivity (`<`, `<=`, `==`, `>=`, `>`)
///
/// Given `A: PartialOrd<A>`,<br>
/// `let a: A`,<br>
/// `let b: A`,<br>
/// `let c: A`:
///
/// * **`a < b && b < c` implies `a < c`**
/// * **`a <= b && b <= c` implies `a <= c`**
///
/// Note that `>` and `>=` are also transitive, but only as a consequence of the other requirements:
///
/// * **`a > b && b > c` implies `a > c`**
/// * **`a >= b && b >= c` implies `a >= c`**
///
/// Also note that the transitivity of `==` is already guaranteed by
/// [`PartialEq`](PartialEq#transitivity).
///
/// ### Across types
///
/// Note that transitivity for more than one type is *not guaranteed*.
///
/// In other words, given `A: PartialOrd<B>, B: PartialOrd<C>`,<br>
/// `let a: A`,<br>
/// `let b: B`,<br>
/// `let c: C`:
///
/// * **`a < b && b < c` *does not necessarily* imply `a < c`**
/// * **`a <= b && b <= c` *does not necessarily* imply `a <= c`**
/// * **`a >= b && b >= c` *does not necessarily* imply `a >= c`**
/// * **`a > b && b > c` *does not necessarily* imply `a > c`**
///
/// Note that types are *allowed* to be transitive in this method, but it is not strictly required.
///
/// ### Between borrows
///
/// The above requirement changes if there is a [`Borrow`] relation between types.
///
/// Given `A: PartialOrd<B>, B: PartialOrd<C>, A: PartialOrd<C>`<br>
/// and `A: Borrow<D>, B: Borrow<D>, C: Borrow<D>`,<br>
/// and `D: PartialOrd<D>`,<br>
/// `let a: A`,<br>
/// `let b: B`,<br>
/// `let c: C`:
///
/// * **`a < b && b < c` *does* imply `a < c`**
/// * **`a <= b && b <= c` *does* imply `a <= c`**
/// * **`a >= b && b >= c` *does* imply `a >= c`**
/// * **`a > b && b > c` *does* imply `a > c`**
/// * In the above, any value can be replaced with its [`borrow`]ed version
///   without changing the result, assuming `PartialOrd` is still implemented for the resulting
///   combination of operands.
///
/// Note that this means that implementing [`Borrow`] is a potentially breaking change. See the
/// documentation for [`Borrow`](crate::borrow::Borrow#compatibility-hazards) for more details.
///
/// # Corollaries
///
/// There are several properties that are implicitly guaranteed by the requirements above.
///
/// In the below examples, all variables are the same type `A: PartialOrd<A>`.
///
/// ## Uniqueness (`<`, `==`, `>`)
///
/// Given how we already defined the result for when `a.partial_cmp(&b)` is `Some(_)`, we can
/// similarly define what it means to be `None`:
///
/// * **`!(a < b) && !(a == b) && !(a > b)` if and only if `a.partial_cmp(&b) == None`**
///
/// We can also note that our definition of `partial_cmp` guarantees that at most one of the below
/// is true, with potentially none of them being true:
///
/// * `a < b`
/// * `a == b`
/// * `a > b`
///
/// This is effectively guaranteed by the return type of `partial_cmp`, and how the various
/// operators are defined.
///
/// ## Irreflexivity (`<`, `>`)
///
/// Duality implies following, since you can't have `a < a` and `a > a` at the same time:
///
/// - **`!(a < a)`**
/// - **`!(a > a)`**
///
/// # Duality (`<=`, `>=`)
///
/// Duality also applies to the weak operations as well:
///
/// * **`a <= b` if and only if `b >= a`**
///
/// <details><summary><b>Click here to view a proof.</b></summary>
///
/// * By cases:
///     * If `partial_cmp(&a, &b) == Some(Less)`:
///         1. `a < b` (case is definition of `<`)
///         2. `a < b || a == b` (1. `||` anything)
///         3. `a <= b` (2. is definition of `<=`)
///         4. `b > a` (duality of 1.)
///         5. `b > a || b == a` (4. `||` anything)
///         6. `b >= a` (5. is definition of `>=`)
///         7. `a <= b` if and only if `b >= a` (equivalence between 3. and 6.)
///     * If `partial_cmp(&a, &b) == Some(Equal)`:
///         1. `a == b` (case is definition of `==`)
///         2. `a == b || a < b` (1. `||` anything)
///         3. `a <= b` (2. is definition of `<=`)
///         4. `b == a` (symmetry of 1.)
///         5. `b == a || b > a` (4. `||` anything)
///         6. `b >= a` (5. is definition of `>=`)
///         7. `a <= b` if and only if `b >= a` (equivalence between 3. and 6.)
///     * If `partial_cmp(&a, &b) == Some(Greater)`:
///         1. `a > b` (case is definition of `>`)
///         2. `!(a < b)` (uniqueness of 1.)
///         3. `!(a == b)` (uniqueness of 1.)
///         4. `!(a < b) && !(a == b)` (2. `&&` 3.)
///         5. `!(a < b || a == b)` (factoring `!` from 4.
///         6. `!(a <= b)` (definition of `<=` in 5.)
///         7. `b < a` (duality of 1.)
///         8. `!(b > a)` (uniqueness of 7.)
///         9. `!(b == a)` (uniqueness of 7.)
///         10. `!(b > a) && !(b == a)` (8. `&&` 9.)
///         11. `!(b >= a)` (9. `&&` 10.)
///         12. `!(a >= b)` if and only if `!(b <= a)` (equivalence between 6. and 11.)
///         13. `a >= b` if and only if `b <= a` (remove `!` from 12.)
///     * If `partial_cmp(&a, &b) == None`:
///         1. `!(a < b) && !(a == b) && !(a > b)` (case definition)
///         2. `!(a < b)` (from 1.)
///         3. `!(a == b)` (from 1.)
///         4. `!(b > a)` (duality of 2.)
///         5. `!(b == a)` (symmetry of 3.)
///         6. `!(a < b) && !(a == b)` (2. `&&` 3.)
///         7. `!(a < b || a == b)` (factoring `!` from 6.)
///         8. `!(a <= b)` (7. is definition of `<=`)
///         9. `!(b > a) && !(b == a)` (4. `&&` 5.)
///         10. `!(b > a || b == a)` (factoring `!` from 9.)
///         11. `!(b >= a)` (10. is definition of `<=`)
///         12. `!(a <= b)` if and only if `!(b >= a)` (equivalence between 8. and 11.)
///         13. `a <= b` if and only if `b >= a` (factoring `!` from 12.)
///
/// </details>
///
/// ## Reversal
///
/// `partial_cmp` can always be computed for swapped operands, given the properties we've defined:
///
/// * **`partial_cmp(&a, &b) == Some(Less)` if and only if `partial_cmp(&b, &a) == Some(Greater)`**
/// * **`partial_cmp(&a, &b) == Some(Equal)` if and only if `partial_cmp(&b, &a) == Some(Equal)`**
/// * **`partial_cmp(&a, &b) == Some(Greater)` if and only if `partial_cmp(&b, &a) == Some(Less)`**
/// * **`partial_cmp(&a, &b) == None` if and only if `partial_cmp(&b, &a) == None`**
///
/// ## Substitutability
///
/// Our intuition on equality indicating "substitutability" holds for `PartialOrd`:
///
/// * **If `a == b`, then for *any expression* containing only boolean operations and ordering
///   relations (`<`, `<=`, `==`, `!=`, `>=`, `>`) involving other values of type `A`, replacing
///   all instances of `a` with `b` in the expression will create an equivalent expression.**
///
/// Note that such guarantees cannot be generalized beyond ordering relations because in general,
/// types have no obligation to uphold that `a == b` means that *any* method involving `a` or `b`
/// will be identical, only methods involving [`PartialEq`] and `PartialOrd`.
///
/// We also cannot guarantee this holds when comparing different types because transitivity is not
/// guaranteed across types. However, the above *does hold* across [`borrow`]s according to the
/// rules in the [between borrows](#between-borrows) section above.
///
/// <details><summary><b>The actual proof for this is quite lengthy:</b></summary>
///
/// Essentially, we must prove by cases that we get the same ordering after performing the
/// substitution. We will use `c` as a stand-in for a third value being compared, whose relation to
/// `a` and `b` is unknown, where `let c: A`.
///
/// Let's list all the possible substitutions for `partial_cmp`:
///
/// * `partial_cmp(&a, &a)` substitutes to `partial_cmp(&b, &b)`
/// * `partial_cmp(&a, &b)` substitutes to `partial_cmp(&b, &b)`
/// * `partial_cmp(&a, &c)` substitutes to `partial_cmp(&b, &c)`
/// * `partial_cmp(&b, &a)` substitutes to `partial_cmp(&b, &b)`
/// * `partial_cmp(&c, &a)` substitutes to `partial_cmp(&c, &b)`
///
/// We can actually prove that, if `a == b`, `a == a` also holds:
///
/// 1. `a == b` (assumption)
/// 2. `a <= b && b <= a` implies `a <= a` (transitivity of `<=`)
/// 3. `a < b || a == b` (anything `||` 1.)
/// 4. `a <= b` (3. is definition of `<=`)
/// 5. `b == a` (symmetry of 1.)
/// 6. `b < a || b == a` (anything `||` 5.)
/// 7. `b <= a` (6. is definition of `>=`)
/// 8. `a <= b && b <= a` (4. `&&` 7.)
/// 9. `a <= a` (from 2. and 8.)
/// 10. `a < a || a == a` (definition of 9.)
/// 11. `!(a < a)` (irreflexivity of `<`)
/// 12. `a == a` (from 10. and 11.)
///
/// And, by symmetry of `==`, this also means that `b == b` holds. We can now use this to fill in
/// most of our substitutions:
///
/// * `partial_cmp(&a, &a) == Some(Equal)` substitutes to `partial_cmp(&b, &b) == Some(Equal)`
/// * `partial_cmp(&a, &b) == Some(Equal)` substitutes to `partial_cmp(&b, &b) == Some(Equal)`
/// * `partial_cmp(&b, &a) == Some(Equal)` substitutes to `partial_cmp(&b, &b) == Some(Equal)`
///
/// This leaves the following cases:
///
/// 1. `partial_cmp(&a, &c)` substitutes to `partial_cmp(&b, &c)`
/// 2. `partial_cmp(&c, &a)` substitutes to `partial_cmp(&c, &b)`
///
/// And really, we can just check the first case, because while swapping operands changes the
/// result, we would be applying the same change to both sides, and so we just need to prove that
/// one of these cases is equivalent. We can exhaustively check each option for `partial_cmp`:
///
/// * If `partial_cmp(&a, &c) == Some(Less)`:
///     1. `a == b` (assumption)
///     2. `a < c` (case is definition of `<`)
///     3. `b <= a && a <= c` implies `b <= c` (transitivity of `<=`)
///     4. `b == a` (symmetry of 1.)
///     5. `b < a || b == a` (anything `||` 4.)
///     6. `b <= a` (5. is definition of `<=`)
///     7. `a < c || a == c` (2. `||` anything)
///     8. `a <= c` (7. is definition of `<=`)
///     9. `b <= a && a <= c` (6. `&&` 8.)
///     10. `b <= c` (from 3. and 9.)
///     11. `b < c || b == c` (definition of 10.)
///     12. `a == b && b == c` implies `a == c` (transitivity of `==`)
///     13. `!(a == c)` implies `!(a == b && b == c)` (contrapositive of 12.)
///     14. `!(a == c)` (uniqueness of 2.)
///     15. `!(a == b && b == c)` (from 13. and 14.)
///     16. `!(a == b) || !(b == c)` (distributing `!` into 15.)
///     17. `!(b == c)` (from 1. and 16.)
///     18. `b < c` (from 11. and 17.)
///     19. `partial_cmp(&b, &c) == Some(Less)` (18. is definition)
/// * If `partial_cmp(&a, &c) == Some(Equal)`:
///     1. `a == b` (assumption)
///     2. `a == c` (case is definition of `==`)
///     3. `b == a && a == c` implies `b == c` (transitivity of `==`)
///     4. `b == a` (symmetry of 1.)
///     5. `b == a && a == c` (4. `&&` 2.)
///     6. `b == c` (from 3. and 5.)
///     7. `partial_cmp(&b, &c) == Some(Equal)` (6. is definition)
/// * If `partial_cmp(&a, &c) == Some(Greater)`:
///     * If you swap `<` and `>` from the `Some(Less)` case, you similarly can compute that
///       `partial_cmp(&b, &c) == Some(Greater)` here.
/// * If `partial_cmp(&a, &c) == None`:
///     1. `a == b` (assumption)
///     2. `!(a < c) && !(a == c) && !(a > c)` (case definition)
///     3. `a == b && b == c` implies `a == c` (transitivity of `==`)
///     4. `!(a == c)` implies `!(a == b && b == c)` (contrapositive of 3.)
///     5. `!(a == c)` (from 2.)
///     6. `!(a == b && b == c)` (from 4. and 5.)
///     7. `!(a == b) || !(b == c)` (distributing `!` into 6.)
///     8. `!(b == c)` (false 1. `||` anything)
///     9. `a <= b && b <= c` implies `a <= c` (transitivity of `<=`)
///     10. `!(a <= c)` implies `!(a <= b && b <= c)` (contrapositive of 9.)
///     11. `!(a < c) && !(a == c)` (from 2.)
///     12. `!(a <= c)` (11 is definition of `<=`)
///     13. `!(a <= b && b <= c)` (from 10. and 12.)
///     14. `!(a <= b) || !(b <= c)` (distributing `!` into 13.)
///     15. `!(a < b || a == b) || !(b <= c)` (definition of `<=` in 14.)
///     16. `a < b || a == b` (anything `||` 1.)
///     17. `!(b <= c)` (from 17. and 15.)
///     18. `!(b < c || b == c)` (definition of `<=` in 17.)
///     19. `!(b < c) && !(b == c)` (distributing `!` into 18.)
///     20. `!(b < c)` (from 19.)
///     21. `!(b > c)` (9. to 20. swapping `<` and `>`)
///     22. `!(b < c) && !(b == c) && !(b > c)` (19. `&&` 21.)
///     23. `partial_cmp(&b, &c) == None` (22. is definition)
///
/// </details>
///
/// # Safety
///
/// Violating the requirements of this trait is a *logic error*.
/// The behavior resulting from a logic error is not specified,
/// but users of the trait must ensure that such logic errors *do not* result in undefined behavior.
/// This means that `unsafe` code *must not* rely on the correctness of these methods.
///
/// # Other traits
///
/// If [`Ord`] is also implemented for `Self` and `Rhs`, it must also be consistent with
/// `PartialOrd`. It's easy to accidentally make them disagree by deriving some of the traits and
/// manually implementing others.
///
/// See the documentation for [`Ord`] for its specific requirements.
///
/// # "Partial order"
///
/// While [`PartialEq`] explicitly corresponds to a [partial equivalence relation], it is not the
/// case that [`PartialOrd`] corresponds to a [partial order], according to some definitions.
///
/// [partial equivalence relation]: https://en.wikipedia.org/wiki/Partial_equivalence_relation
/// [partial order]: https://en.wikipedia.org/wiki/Partial_order
///
/// Note that the definition of `<` and `>` *does* meet the standard requirements for a strict
/// partial order, given our below rules:
///
/// * **Irreflexivity** (`!(a < a)` and `!(a > a)`)
/// * **Transitivity** (`a < b && b < c` implies `a < c` and `a > b && b > c` implies `a > c`)
/// * **Asymmetry** (`a < b` implies `!(b < a)`)
///
/// However, our definition of `<=` and `>=` *does not* meet the requirements for a weak or
/// "non-strict" partial order. Specifically, it fails the requirement of reflexivity:
///
/// * **Reflexivity** (`a <= a` and `a >= a`) is not required, since `partial_cmp(&a, &a) == None`
///   fails this case.
///
/// Note that the common terms "weak" and "strict" have nothing to do with a "strength" of the
/// ordering guarantees, whatever that might mean, but instead whether the ordering operator
/// includes equality.
///
/// # Derivable
///
/// This trait can be used with `#[derive]`. When `derive`d on structs, it will produce a
/// [lexicographic ordering] based on the top-to-bottom declaration order of the struct's members.
///
/// [lexicographic ordering]: https://en.wikipedia.org/wiki/Lexicographic_order
///
/// When `derive`d on enums, variants are primarily ordered by their discriminants. Secondarily,
/// they are ordered by their fields. By default, the discriminant is smallest for variants at the
/// top, and largest for variants at the bottom. Here's an example:
///
/// ```
/// #[derive(PartialEq, PartialOrd)]
/// enum E {
///     Top,
///     Bottom,
/// }
///
/// assert!(E::Top < E::Bottom);
/// ```
///
/// However, manually setting the discriminants will result in the ordering based upon the values
/// set:
///
/// ```
/// #[derive(PartialEq, PartialOrd)]
/// enum E {
///     Top = 2,
///     Bottom = 1,
/// }
///
/// assert!(E::Bottom < E::Top);
/// ```
///
/// # Examples
///
/// ## How can I implement `PartialOrd`?
///
/// `PartialOrd` only requires implementation of the [`partial_cmp`] method, with the others
/// generated from default implementations.
///
/// However it remains possible to implement the others separately for types which do not have a
/// total order. For example, for floating point numbers, `!(NaN < 0)` and `!(NaN >= 0)`
/// (cf. IEEE 754-2008 section 5.11).
///
/// `PartialOrd` requires your type to be [`PartialEq`].
///
/// If your type is [`Ord`], you can implement [`partial_cmp`] by using [`cmp`]:
///
/// ```
/// use std::cmp::Ordering;
///
/// struct Person {
///     id: u32,
///     name: String,
///     height: u32,
/// }
///
/// impl PartialOrd for Person {
///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
///         Some(self.cmp(other))
///     }
/// }
///
/// impl Ord for Person {
///     fn cmp(&self, other: &Self) -> Ordering {
///         self.height.cmp(&other.height)
///     }
/// }
///
/// impl PartialEq for Person {
///     fn eq(&self, other: &Self) -> bool {
///         self.height == other.height
///     }
/// }
///
/// impl Eq for Person {}
/// ```
///
/// You may also find it useful to use [`partial_cmp`] on your type's fields. Here is an example of
/// `Person` types who have a floating-point `height` field that is the only field to be used for
/// sorting:
///
/// ```
/// use std::cmp::Ordering;
///
/// struct Person {
///     id: u32,
///     name: String,
///     height: f64,
/// }
///
/// impl PartialOrd for Person {
///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
///         self.height.partial_cmp(&other.height)
///     }
/// }
///
/// impl PartialEq for Person {
///     fn eq(&self, other: &Self) -> bool {
///         self.height == other.height
///     }
/// }
/// ```
///
/// ## Examples of incorrect `PartialOrd` implementations
///
/// ```
/// use std::cmp::Ordering;
///
/// #[derive(PartialEq, Debug)]
/// struct Character {
///     health: u32,
///     experience: u32,
/// }
///
/// impl PartialOrd for Character {
///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
///         Some(self.health.cmp(&other.health))
///     }
/// }
///
/// let a = Character {
///     health: 10,
///     experience: 5,
/// };
/// let b = Character {
///     health: 10,
///     experience: 77,
/// };
///
/// // Mistake: `PartialEq` and `PartialOrd` disagree with each other.
///
/// assert_eq!(a.partial_cmp(&b).unwrap(), Ordering::Equal); // a == b according to `PartialOrd`.
/// assert_ne!(a, b); // a != b according to `PartialEq`.
/// ```
///
/// ## Using `PartialOrd`
///
/// ```
/// let x: u32 = 0;
/// let y: u32 = 1;
///
/// assert_eq!(x < y, true);
/// assert_eq!(x.lt(&y), true);
/// assert_eq!(x <= y, true);
/// assert_eq!(x.le(&y), true);
/// assert_eq!(x >= y, false);
/// assert_eq!(x.ge(&y), false);
/// assert_eq!(x > y, false);
/// assert_eq!(x.gt(&y), false);
/// ```
///
/// [`partial_cmp`]: PartialOrd::partial_cmp
/// [`cmp`]: Ord::cmp
/// [`Borrow`]: crate::borrow::Borrow
/// [`borrow`]: crate::borrow::Borrow::borrow
#[lang = "partial_ord"]
#[stable(feature = "rust1", since = "1.0.0")]
#[doc(alias = ">")]
#[doc(alias = "<")]
#[doc(alias = "<=")]
#[doc(alias = ">=")]
#[diagnostic::on_unimplemented(
    message = "can't compare `{Self}` with `{Rhs}`",
    label = "no implementation for `{Self} < {Rhs}` and `{Self} > {Rhs}`"
)]
#[rustc_diagnostic_item = "PartialOrd"]
#[allow(multiple_supertrait_upcastable)] // FIXME(sized_hierarchy): remove this
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const trait PartialOrd<Rhs: PointeeSized = Self>:
    [const] PartialEq<Rhs> + PointeeSized
{
    /// This method returns an ordering between `self` and `other` values if one exists.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::cmp::Ordering;
    ///
    /// let result = 1.0.partial_cmp(&2.0);
    /// assert_eq!(result, Some(Ordering::Less));
    ///
    /// let result = 1.0.partial_cmp(&1.0);
    /// assert_eq!(result, Some(Ordering::Equal));
    ///
    /// let result = 2.0.partial_cmp(&1.0);
    /// assert_eq!(result, Some(Ordering::Greater));
    /// ```
    ///
    /// When comparison is impossible:
    ///
    /// ```
    /// let result = f64::NAN.partial_cmp(&1.0);
    /// assert_eq!(result, None);
    /// ```
    #[must_use]
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_diagnostic_item = "cmp_partialord_cmp"]
    fn partial_cmp(&self, other: &Rhs) -> Option<Ordering>;

    /// Tests less than (for `self` and `other`) and is used by the `<` operator.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(1.0 < 1.0, false);
    /// assert_eq!(1.0 < 2.0, true);
    /// assert_eq!(2.0 < 1.0, false);
    /// ```
    #[inline]
    #[must_use]
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_diagnostic_item = "cmp_partialord_lt"]
    fn lt(&self, other: &Rhs) -> bool {
        self.partial_cmp(other).is_some_and(Ordering::is_lt)
    }

    /// Tests less than or equal to (for `self` and `other`) and is used by the
    /// `<=` operator.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(1.0 <= 1.0, true);
    /// assert_eq!(1.0 <= 2.0, true);
    /// assert_eq!(2.0 <= 1.0, false);
    /// ```
    #[inline]
    #[must_use]
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_diagnostic_item = "cmp_partialord_le"]
    fn le(&self, other: &Rhs) -> bool {
        self.partial_cmp(other).is_some_and(Ordering::is_le)
    }

    /// Tests greater than (for `self` and `other`) and is used by the `>`
    /// operator.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(1.0 > 1.0, false);
    /// assert_eq!(1.0 > 2.0, false);
    /// assert_eq!(2.0 > 1.0, true);
    /// ```
    #[inline]
    #[must_use]
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_diagnostic_item = "cmp_partialord_gt"]
    fn gt(&self, other: &Rhs) -> bool {
        self.partial_cmp(other).is_some_and(Ordering::is_gt)
    }

    /// Tests greater than or equal to (for `self` and `other`) and is used by
    /// the `>=` operator.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(1.0 >= 1.0, true);
    /// assert_eq!(1.0 >= 2.0, false);
    /// assert_eq!(2.0 >= 1.0, true);
    /// ```
    #[inline]
    #[must_use]
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_diagnostic_item = "cmp_partialord_ge"]
    fn ge(&self, other: &Rhs) -> bool {
        self.partial_cmp(other).is_some_and(Ordering::is_ge)
    }

    /// If `self == other`, returns `Continue(())`.
    /// Otherwise, returns `Break(self < other)`, or equivalently `Break(self <= other)`.
    /// The only difference when chaining `<` and `<=` is how an equality result is
    /// interpreted at the end of the chain.
    ///
    /// This is useful for chaining together calls when implementing a lexical
    /// `PartialOrd::lt`, as it allows types (like primitives) which can cheaply
    /// check `==` and `<` separately to do rather than needing to calculate
    /// (then optimize out) the three-way `Ordering` result.
    #[inline]
    // Added to improve the behaviour of tuples; not necessarily stabilization-track.
    #[unstable(feature = "partial_ord_chaining_methods", issue = "none")]
    #[doc(hidden)]
    fn __chaining_less(&self, other: &Rhs) -> ControlFlow<bool> {
        default_chaining_impl(self, other, Ordering::is_lt)
    }

    /// Same as `__chaining_less`, but for `>`/`>=` instead of `<`/`<=`.
    #[inline]
    #[unstable(feature = "partial_ord_chaining_methods", issue = "none")]
    #[doc(hidden)]
    fn __chaining_greater(&self, other: &Rhs) -> ControlFlow<bool> {
        default_chaining_impl(self, other, Ordering::is_gt)
    }
}

#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
const fn default_chaining_impl<T, U>(
    lhs: &T,
    rhs: &U,
    p: impl [const] FnOnce(Ordering) -> bool + [const] Destruct,
) -> ControlFlow<bool>
where
    T: [const] PartialOrd<U> + PointeeSized,
    U: PointeeSized,
{
    // It's important that this only call `partial_cmp` once, not call `eq` then
    // one of the relational operators.  We don't want to `bcmp`-then-`memcp` a
    // `String`, for example, or similarly for other data structures (#108157).
    match <T as PartialOrd<U>>::partial_cmp(lhs, rhs) {
        Some(Equal) => ControlFlow::Continue(()),
        Some(c) => ControlFlow::Break(p(c)),
        None => ControlFlow::Break(false),
    }
}

/// Derive macro generating an impl of the trait [`PartialOrd`].
/// The behavior of this macro is described in detail [here](PartialOrd#derivable).
#[rustc_builtin_macro]
#[stable(feature = "builtin_macro_prelude", since = "1.38.0")]
#[allow_internal_unstable(core_intrinsics)]
pub macro PartialOrd($item:item) {
    /* compiler built-in */
}

/// Compares and returns the minimum of two values.
///
/// Returns the first argument if the comparison determines them to be equal.
///
/// Internally uses an alias to [`Ord::min`].
///
/// # Examples
///
/// ```
/// use std::cmp;
///
/// assert_eq!(cmp::min(1, 2), 1);
/// assert_eq!(cmp::min(2, 2), 2);
/// ```
/// ```
/// use std::cmp::{self, Ordering};
///
/// #[derive(Eq)]
/// struct Equal(&'static str);
///
/// impl PartialEq for Equal {
///     fn eq(&self, other: &Self) -> bool { true }
/// }
/// impl PartialOrd for Equal {
///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(Ordering::Equal) }
/// }
/// impl Ord for Equal {
///     fn cmp(&self, other: &Self) -> Ordering { Ordering::Equal }
/// }
///
/// assert_eq!(cmp::min(Equal("v1"), Equal("v2")).0, "v1");
/// ```
#[inline]
#[must_use]
#[stable(feature = "rust1", since = "1.0.0")]
#[rustc_diagnostic_item = "cmp_min"]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const fn min<T: [const] Ord + [const] Destruct>(v1: T, v2: T) -> T {
    v1.min(v2)
}

/// Returns the minimum of two values with respect to the specified comparison function.
///
/// Returns the first argument if the comparison determines them to be equal.
///
/// The parameter order is preserved when calling the `compare` function, i.e. `v1` is
/// always passed as the first argument and `v2` as the second.
///
/// # Examples
///
/// ```
/// use std::cmp;
///
/// let abs_cmp = |x: &i32, y: &i32| x.abs().cmp(&y.abs());
///
/// let result = cmp::min_by(2, -1, abs_cmp);
/// assert_eq!(result, -1);
///
/// let result = cmp::min_by(2, -3, abs_cmp);
/// assert_eq!(result, 2);
///
/// let result = cmp::min_by(1, -1, abs_cmp);
/// assert_eq!(result, 1);
/// ```
#[inline]
#[must_use]
#[stable(feature = "cmp_min_max_by", since = "1.53.0")]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const fn min_by<T: [const] Destruct, F: [const] FnOnce(&T, &T) -> Ordering>(
    v1: T,
    v2: T,
    compare: F,
) -> T {
    if compare(&v1, &v2).is_le() { v1 } else { v2 }
}

/// Returns the element that gives the minimum value from the specified function.
///
/// Returns the first argument if the comparison determines them to be equal.
///
/// # Examples
///
/// ```
/// use std::cmp;
///
/// let result = cmp::min_by_key(2, -1, |x: &i32| x.abs());
/// assert_eq!(result, -1);
///
/// let result = cmp::min_by_key(2, -3, |x: &i32| x.abs());
/// assert_eq!(result, 2);
///
/// let result = cmp::min_by_key(1, -1, |x: &i32| x.abs());
/// assert_eq!(result, 1);
/// ```
#[inline]
#[must_use]
#[stable(feature = "cmp_min_max_by", since = "1.53.0")]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const fn min_by_key<T, F, K>(v1: T, v2: T, mut f: F) -> T
where
    T: [const] Destruct,
    F: [const] FnMut(&T) -> K + [const] Destruct,
    K: [const] Ord + [const] Destruct,
{
    if f(&v2) < f(&v1) { v2 } else { v1 }
}

/// Compares and returns the maximum of two values.
///
/// Returns the second argument if the comparison determines them to be equal.
///
/// Internally uses an alias to [`Ord::max`].
///
/// # Examples
///
/// ```
/// use std::cmp;
///
/// assert_eq!(cmp::max(1, 2), 2);
/// assert_eq!(cmp::max(2, 2), 2);
/// ```
/// ```
/// use std::cmp::{self, Ordering};
///
/// #[derive(Eq)]
/// struct Equal(&'static str);
///
/// impl PartialEq for Equal {
///     fn eq(&self, other: &Self) -> bool { true }
/// }
/// impl PartialOrd for Equal {
///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(Ordering::Equal) }
/// }
/// impl Ord for Equal {
///     fn cmp(&self, other: &Self) -> Ordering { Ordering::Equal }
/// }
///
/// assert_eq!(cmp::max(Equal("v1"), Equal("v2")).0, "v2");
/// ```
#[inline]
#[must_use]
#[stable(feature = "rust1", since = "1.0.0")]
#[rustc_diagnostic_item = "cmp_max"]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const fn max<T: [const] Ord + [const] Destruct>(v1: T, v2: T) -> T {
    v1.max(v2)
}

/// Returns the maximum of two values with respect to the specified comparison function.
///
/// Returns the second argument if the comparison determines them to be equal.
///
/// The parameter order is preserved when calling the `compare` function, i.e. `v1` is
/// always passed as the first argument and `v2` as the second.
///
/// # Examples
///
/// ```
/// use std::cmp;
///
/// let abs_cmp = |x: &i32, y: &i32| x.abs().cmp(&y.abs());
///
/// let result = cmp::max_by(3, -2, abs_cmp) ;
/// assert_eq!(result, 3);
///
/// let result = cmp::max_by(1, -2, abs_cmp);
/// assert_eq!(result, -2);
///
/// let result = cmp::max_by(1, -1, abs_cmp);
/// assert_eq!(result, -1);
/// ```
#[inline]
#[must_use]
#[stable(feature = "cmp_min_max_by", since = "1.53.0")]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const fn max_by<T: [const] Destruct, F: [const] FnOnce(&T, &T) -> Ordering>(
    v1: T,
    v2: T,
    compare: F,
) -> T {
    if compare(&v1, &v2).is_gt() { v1 } else { v2 }
}

/// Returns the element that gives the maximum value from the specified function.
///
/// Returns the second argument if the comparison determines them to be equal.
///
/// # Examples
///
/// ```
/// use std::cmp;
///
/// let result = cmp::max_by_key(3, -2, |x: &i32| x.abs());
/// assert_eq!(result, 3);
///
/// let result = cmp::max_by_key(1, -2, |x: &i32| x.abs());
/// assert_eq!(result, -2);
///
/// let result = cmp::max_by_key(1, -1, |x: &i32| x.abs());
/// assert_eq!(result, -1);
/// ```
#[inline]
#[must_use]
#[stable(feature = "cmp_min_max_by", since = "1.53.0")]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const fn max_by_key<T, F, K>(v1: T, v2: T, mut f: F) -> T
where
    T: [const] Destruct,
    F: [const] FnMut(&T) -> K + [const] Destruct,
    K: [const] Ord + [const] Destruct,
{
    if f(&v2) < f(&v1) { v1 } else { v2 }
}

/// Compares and sorts two values, returning minimum and maximum.
///
/// Returns `[v1, v2]` if the comparison determines them to be equal.
///
/// # Examples
///
/// ```
/// #![feature(cmp_minmax)]
/// use std::cmp;
///
/// assert_eq!(cmp::minmax(1, 2), [1, 2]);
/// assert_eq!(cmp::minmax(2, 1), [1, 2]);
///
/// // You can destructure the result using array patterns
/// let [min, max] = cmp::minmax(42, 17);
/// assert_eq!(min, 17);
/// assert_eq!(max, 42);
/// ```
/// ```
/// #![feature(cmp_minmax)]
/// use std::cmp::{self, Ordering};
///
/// #[derive(Eq)]
/// struct Equal(&'static str);
///
/// impl PartialEq for Equal {
///     fn eq(&self, other: &Self) -> bool { true }
/// }
/// impl PartialOrd for Equal {
///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(Ordering::Equal) }
/// }
/// impl Ord for Equal {
///     fn cmp(&self, other: &Self) -> Ordering { Ordering::Equal }
/// }
///
/// assert_eq!(cmp::minmax(Equal("v1"), Equal("v2")).map(|v| v.0), ["v1", "v2"]);
/// ```
#[inline]
#[must_use]
#[unstable(feature = "cmp_minmax", issue = "115939")]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const fn minmax<T>(v1: T, v2: T) -> [T; 2]
where
    T: [const] Ord,
{
    if v2 < v1 { [v2, v1] } else { [v1, v2] }
}

/// Returns minimum and maximum values with respect to the specified comparison function.
///
/// Returns `[v1, v2]` if the comparison determines them to be equal.
///
/// The parameter order is preserved when calling the `compare` function, i.e. `v1` is
/// always passed as the first argument and `v2` as the second.
///
/// # Examples
///
/// ```
/// #![feature(cmp_minmax)]
/// use std::cmp;
///
/// let abs_cmp = |x: &i32, y: &i32| x.abs().cmp(&y.abs());
///
/// assert_eq!(cmp::minmax_by(-2, 1, abs_cmp), [1, -2]);
/// assert_eq!(cmp::minmax_by(-1, 2, abs_cmp), [-1, 2]);
/// assert_eq!(cmp::minmax_by(-2, 2, abs_cmp), [-2, 2]);
///
/// // You can destructure the result using array patterns
/// let [min, max] = cmp::minmax_by(-42, 17, abs_cmp);
/// assert_eq!(min, 17);
/// assert_eq!(max, -42);
/// ```
#[inline]
#[must_use]
#[unstable(feature = "cmp_minmax", issue = "115939")]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const fn minmax_by<T, F>(v1: T, v2: T, compare: F) -> [T; 2]
where
    F: [const] FnOnce(&T, &T) -> Ordering,
{
    if compare(&v1, &v2).is_le() { [v1, v2] } else { [v2, v1] }
}

/// Returns minimum and maximum values with respect to the specified key function.
///
/// Returns `[v1, v2]` if the comparison determines them to be equal.
///
/// # Examples
///
/// ```
/// #![feature(cmp_minmax)]
/// use std::cmp;
///
/// assert_eq!(cmp::minmax_by_key(-2, 1, |x: &i32| x.abs()), [1, -2]);
/// assert_eq!(cmp::minmax_by_key(-2, 2, |x: &i32| x.abs()), [-2, 2]);
///
/// // You can destructure the result using array patterns
/// let [min, max] = cmp::minmax_by_key(-42, 17, |x: &i32| x.abs());
/// assert_eq!(min, 17);
/// assert_eq!(max, -42);
/// ```
#[inline]
#[must_use]
#[unstable(feature = "cmp_minmax", issue = "115939")]
#[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
pub const fn minmax_by_key<T, F, K>(v1: T, v2: T, mut f: F) -> [T; 2]
where
    F: [const] FnMut(&T) -> K + [const] Destruct,
    K: [const] Ord + [const] Destruct,
{
    if f(&v2) < f(&v1) { [v2, v1] } else { [v1, v2] }
}

/// Calls `mac` on lists of arguments from size `0` to `1 + count($y)`.
macro impl_for_tuples_up_to($mac:ident! { $($x:ident, $($y:ident,)*)? }) {
    $(impl_for_tuples_up_to! {
        $mac! { $($y,)* }
    })?
    $mac! { $($x, $($y,)*)? }
}

/// Calls each `mac` on lists of arguments from size zero to twelve.
macro impl_tuples($($mac:ident,)+) {
    $(impl_for_tuples_up_to! { $mac! { x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, } })+
}

/// Implementation detail for [`smallest`] and [`largest`].
/// Marker indicating that `Self` is a tuple where all members are of the type `T`.
/// Cannot be an associated type as we require the empty tuple to implement this trait
/// for all types `T`.
#[diagnostic::on_unimplemented(message = "`{Self}` is not a homogeneous tuple")]
#[unstable(feature = "cmp_splat_internals", issue = "160728")]
trait HomogeneousTuple<T>: crate::marker::Tuple {}

/// Implements [`HomogeneousTuple`] for a provided tuple.
macro impl_homogeneous_tuple($($x:ident,)*) {
    #[unstable(feature = "cmp_splat_internals", issue = "160728")]
    impl<T> HomogeneousTuple<T> for ($(${ignore($x)}T,)*) { }
}

impl_tuples! {
    impl_homogeneous_tuple,
}

/// Compares and returns the minimum of the provided values.
///
/// Returns the first argument if the comparison determines them to be equal.
///
/// Internally uses [`Ord::min`].
///
/// # Examples
///
/// ```
/// #![feature(cmp_splat)]
/// use std::cmp;
///
/// assert_eq!(cmp::smallest(1), 1);
/// assert_eq!(cmp::smallest(1, 2), 1);
/// assert_eq!(cmp::smallest(3, 2, 1), 1);
/// assert_eq!(cmp::smallest(1, 2, 3, 4), 1);
/// ```
/// ```
/// #![feature(cmp_splat)]
/// use std::cmp::{self, Ordering};
///
/// #[derive(Eq)]
/// struct Equal(&'static str);
///
/// impl PartialEq for Equal {
///     fn eq(&self, other: &Self) -> bool { true }
/// }
/// impl PartialOrd for Equal {
///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(Ordering::Equal) }
/// }
/// impl Ord for Equal {
///     fn cmp(&self, other: &Self) -> Ordering { Ordering::Equal }
/// }
///
/// assert_eq!(cmp::smallest(Equal("v1"), Equal("v2")).0, "v1");
/// ```
///
/// # Stability
///
/// This function is added in its current form as an experiment in variadic functions.
/// In a future iteration of the feature, this function may be removed in favour of
/// making [`min`] itself variadic instead.
#[inline]
#[must_use]
#[unstable(feature = "cmp_splat", issue = "160728")]
#[rustc_const_unstable(feature = "cmp_splat", issue = "160728")]
#[expect(private_bounds, reason = "`SmallestArgs` is an internal implementation detail")]
#[cfg(not(test))] // FIXME: splat interacts poorly with the double linking of `core` in tests
pub const fn smallest<T: [const] Ord + [const] Destruct>(
    v1: T,
    #[rustc_splat] args: impl [const] SmallestArgs<T>,
) -> T {
    SmallestArgs::smallest(v1, args)
}

/// Implementation detail for [`smallest`].
#[diagnostic::on_unimplemented(message = "`{Self}` is not a valid set of arguments for `smallest`")]
#[unstable(feature = "cmp_splat_internals", issue = "160728")]
#[rustc_const_unstable(feature = "cmp_splat_internals", issue = "160728")]
const trait SmallestArgs<T>: HomogeneousTuple<T> {
    /// Reduces all elements of a homogeneous tuple to its smallest value.
    fn smallest(v1: T, args: Self) -> T;
}

/// Implements [`SmallestArgs`] for a provided tuple if applicable.
macro impl_smallest_args($($x:ident,)*) {
    #[unstable(feature = "cmp_splat_internals", issue = "160728")]
    #[rustc_const_unstable(feature = "cmp_splat_internals", issue = "160728")]
    const impl<T> SmallestArgs<T> for ($(${ignore($x)}T,)*)
    where
        T: [const] Destruct + [const] Ord,
    {
        #[inline(always)] // improves unoptimised codegen
        fn smallest(v1: T, ($($x,)*): Self) -> T {
            v1$(.min($x))*
        }
    }
}

impl_tuples! {
    impl_smallest_args,
}

/// Compares and returns the maximum of the provided values.
///
/// Returns the last argument if the comparison determines them to be equal.
///
/// Internally uses [`Ord::max`].
///
/// # Examples
///
/// ```
/// #![feature(cmp_splat)]
/// use std::cmp;
///
/// assert_eq!(cmp::largest(1), 1);
/// assert_eq!(cmp::largest(1, 2), 2);
/// assert_eq!(cmp::largest(3, 2, 1), 3);
/// assert_eq!(cmp::largest(1, 2, 3, 4), 4);
/// ```
/// ```
/// #![feature(cmp_splat)]
/// use std::cmp::{self, Ordering};
///
/// #[derive(Eq)]
/// struct Equal(&'static str);
///
/// impl PartialEq for Equal {
///     fn eq(&self, other: &Self) -> bool { true }
/// }
/// impl PartialOrd for Equal {
///     fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(Ordering::Equal) }
/// }
/// impl Ord for Equal {
///     fn cmp(&self, other: &Self) -> Ordering { Ordering::Equal }
/// }
///
/// assert_eq!(cmp::largest(Equal("v1"), Equal("v2")).0, "v2");
/// ```
///
/// # Stability
///
/// This function is added in its current form as an experiment in variadic functions.
/// In a future iteration of the feature, this function may be removed in favour of
/// making [`max`] itself variadic instead.
#[inline]
#[must_use]
#[unstable(feature = "cmp_splat", issue = "160728")]
#[rustc_const_unstable(feature = "cmp_splat", issue = "160728")]
#[expect(private_bounds, reason = "`LargestArgs` is an internal implementation detail")]
#[cfg(not(test))] // FIXME: splat interacts poorly with the double linking of `core` in tests
pub const fn largest<T: [const] Ord + [const] Destruct>(
    v1: T,
    #[rustc_splat] args: impl [const] LargestArgs<T>,
) -> T {
    LargestArgs::largest(v1, args)
}

/// Implementation detail for [`largest`].
#[diagnostic::on_unimplemented(message = "`{Self}` is not a valid set of arguments for `largest`")]
#[unstable(feature = "cmp_splat_internals", issue = "160728")]
#[rustc_const_unstable(feature = "cmp_splat_internals", issue = "160728")]
const trait LargestArgs<T>: HomogeneousTuple<T> {
    /// Reduces all elements of a homogeneous tuple to its largest value.
    fn largest(v1: T, args: Self) -> T;
}

/// Implements [`LargestArgs`] for a provided tuple if applicable.
macro impl_largest_args($($x:ident,)*) {
    #[unstable(feature = "cmp_splat_internals", issue = "160728")]
    #[rustc_const_unstable(feature = "cmp_splat_internals", issue = "160728")]
    const impl<T> LargestArgs<T> for ($(${ignore($x)}T,)*)
    where
        T: [const] Destruct + [const] Ord,
    {
        #[inline(always)] // improves unoptimised codegen
        fn largest(v1: T, ($($x,)*): Self) -> T {
            v1$(.max($x))*
        }
    }
}

impl_tuples! {
    impl_largest_args,
}

// Implementation of PartialEq, Eq, PartialOrd and Ord for primitive types
mod impls {
    use crate::cmp::Ordering::{self, Equal, Greater, Less};
    use crate::hint::unreachable_unchecked;
    use crate::marker::PointeeSized;
    use crate::ops::ControlFlow::{self, Break, Continue};
    use crate::panic::const_assert;

    /// Implements `PartialEq` for primitive types.
    ///
    /// Primitive types have a compiler-defined primitive implementation of `==` and `!=`.
    /// This implements the `PartialEq` trait in terms of those primitive implementations.
    ///
    /// NOTE: Calling this on a non-primitive type (such as `()`)
    /// leads to an infinitely-looping self-recursive implementation.
    macro_rules! impl_partial_eq_for_primitive {
        ($($t:ty)*) => ($(
            #[stable(feature = "rust1", since = "1.0.0")]
            #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
            const impl PartialEq for $t {
                #[inline]
                fn eq(&self, other: &Self) -> bool { *self == *other }
                // Override the default to use the primitive implementation for `!=`.
                #[inline]
                fn ne(&self, other: &Self) -> bool { *self != *other }
            }
        )*)
    }

    impl_partial_eq_for_primitive! {
        bool char usize u8 u16 u32 u64 u128 isize i8 i16 i32 i64 i128 f16 f32 f64 f128
    }

    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl PartialEq for () {
        #[inline]
        fn eq(&self, _other: &()) -> bool {
            true
        }
        #[inline]
        fn ne(&self, _other: &()) -> bool {
            false
        }
    }

    macro_rules! eq_impl {
        ($($t:ty)*) => ($(
            #[stable(feature = "rust1", since = "1.0.0")]
            #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
            const impl Eq for $t {}
        )*)
    }

    eq_impl! { () bool char usize u8 u16 u32 u64 u128 isize i8 i16 i32 i64 i128 }

    #[rustfmt::skip]
    macro_rules! partial_ord_methods_primitive_impl {
        () => {
            #[inline(always)]
            fn lt(&self, other: &Self) -> bool { *self <  *other }
            #[inline(always)]
            fn le(&self, other: &Self) -> bool { *self <= *other }
            #[inline(always)]
            fn gt(&self, other: &Self) -> bool { *self >  *other }
            #[inline(always)]
            fn ge(&self, other: &Self) -> bool { *self >= *other }

            // These implementations are the same for `Ord` or `PartialOrd` types
            // because if either is NAN the `==` test will fail so we end up in
            // the `Break` case and the comparison will correctly return `false`.

            #[inline]
            fn __chaining_less(&self, other: &Self) -> ControlFlow<bool> {
                let (lhs, rhs) = (*self, *other);
                // We arbitrarily pick `<` here. Using `<=` gives the same result.
                if lhs == rhs { Continue(()) } else { Break(lhs < rhs) }
            }
            #[inline]
            fn __chaining_greater(&self, other: &Self) -> ControlFlow<bool> {
                let (lhs, rhs) = (*self, *other);
                // We arbitrarily pick `>` here. Using `>=` gives the same result.
                if lhs == rhs { Continue(()) } else { Break(lhs > rhs) }
            }
        };
    }

    macro_rules! partial_ord_impl {
        ($($t:ty)*) => ($(
            #[stable(feature = "rust1", since = "1.0.0")]
            #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
            const impl PartialOrd for $t {
                #[inline]
                fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                    match (*self <= *other, *self >= *other) {
                        (false, false) => None,
                        (false, true) => Some(Greater),
                        (true, false) => Some(Less),
                        (true, true) => Some(Equal),
                    }
                }

                partial_ord_methods_primitive_impl!();
            }
        )*)
    }

    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl PartialOrd for () {
        #[inline]
        fn partial_cmp(&self, _: &()) -> Option<Ordering> {
            Some(Equal)
        }
    }

    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl PartialOrd for bool {
        #[inline]
        fn partial_cmp(&self, other: &bool) -> Option<Ordering> {
            Some(self.cmp(other))
        }

        partial_ord_methods_primitive_impl!();
    }

    partial_ord_impl! { f16 f32 f64 f128 }

    macro_rules! min_max_impl {
        (char) => {
            #[inline]
            fn min(self, other: Self) -> Self {
                let c = u32::min(self as u32, other as u32);
                // SAFETY: it's one of the inputs
                unsafe { char::from_u32_unchecked(c) }
            }

            #[inline]
            fn max(self, other: Self) -> Self {
                let c = u32::max(self as u32, other as u32);
                // SAFETY: it's one of the inputs
                unsafe { char::from_u32_unchecked(c) }
            }
        };
        ($t:ident) => {
            #[inline]
            fn min(self, other: Self) -> Self {
                crate::intrinsics::integer_min(self, other)
            }

            #[inline]
            fn max(self, other: Self) -> Self {
                crate::intrinsics::integer_max(self, other)
            }
        };
    }

    macro_rules! ord_impl {
        ($($t:ident)*) => ($(
            #[stable(feature = "rust1", since = "1.0.0")]
            #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
            const impl PartialOrd for $t {
                #[inline]
                fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                    Some(crate::intrinsics::three_way_compare(*self, *other))
                }

                partial_ord_methods_primitive_impl!();
            }

            #[stable(feature = "rust1", since = "1.0.0")]
            #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
            const impl Ord for $t {
                #[inline]
                fn cmp(&self, other: &Self) -> Ordering {
                    crate::intrinsics::three_way_compare(*self, *other)
                }

                #[inline]
                #[track_caller]
                fn clamp(self, min: Self, max: Self) -> Self
                {
                    const_assert!(
                        min <= max,
                        "min > max",
                        "min > max. min = {min:?}, max = {max:?}",
                        min: $t,
                        max: $t,
                    );
                    if self < min {
                        min
                    } else if self > max {
                        max
                    } else {
                        self
                    }
                }

                min_max_impl!($t);
            }
        )*)
    }

    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl Ord for () {
        #[inline]
        fn cmp(&self, _other: &()) -> Ordering {
            Equal
        }
    }

    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl Ord for bool {
        #[inline]
        fn cmp(&self, other: &bool) -> Ordering {
            // Casting to i8's and converting the difference to an Ordering generates
            // more optimal assembly.
            // See <https://github.com/rust-lang/rust/issues/66780> for more info.
            match (*self as i8) - (*other as i8) {
                -1 => Less,
                0 => Equal,
                1 => Greater,
                // SAFETY: bool as i8 returns 0 or 1, so the difference can't be anything else
                _ => unsafe { unreachable_unchecked() },
            }
        }

        #[inline]
        fn min(self, other: bool) -> bool {
            self & other
        }

        #[inline]
        fn max(self, other: bool) -> bool {
            self | other
        }

        #[inline]
        #[track_caller]
        fn clamp(self, min: bool, max: bool) -> bool {
            const_assert!(
                min <= max,
                "min > max",
                "min > max. min = {min:?}, max = {max:?}",
                min: bool,
                max: bool,
            );
            self.max(min).min(max)
        }
    }

    ord_impl! { char usize u8 u16 u32 u64 u128 isize i8 i16 i32 i64 i128 }

    #[stable(feature = "never_type", since = "1.100.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl PartialEq for ! {
        #[inline]
        fn eq(&self, _: &!) -> bool {
            *self
        }
    }

    #[stable(feature = "never_type", since = "1.100.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl Eq for ! {}

    #[stable(feature = "never_type", since = "1.100.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl PartialOrd for ! {
        #[inline]
        fn partial_cmp(&self, _: &!) -> Option<Ordering> {
            *self
        }
    }

    #[stable(feature = "never_type", since = "1.100.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl Ord for ! {
        #[inline]
        fn cmp(&self, _: &!) -> Ordering {
            *self
        }
    }

    // & pointers

    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl<A: PointeeSized, B: PointeeSized> PartialEq<&B> for &A
    where
        A: [const] PartialEq<B>,
    {
        #[inline]
        fn eq(&self, other: &&B) -> bool {
            PartialEq::eq(*self, *other)
        }
        #[inline]
        fn ne(&self, other: &&B) -> bool {
            PartialEq::ne(*self, *other)
        }
    }
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl<A: PointeeSized, B: PointeeSized> PartialOrd<&B> for &A
    where
        A: [const] PartialOrd<B>,
    {
        #[inline]
        fn partial_cmp(&self, other: &&B) -> Option<Ordering> {
            PartialOrd::partial_cmp(*self, *other)
        }
        #[inline]
        fn lt(&self, other: &&B) -> bool {
            PartialOrd::lt(*self, *other)
        }
        #[inline]
        fn le(&self, other: &&B) -> bool {
            PartialOrd::le(*self, *other)
        }
        #[inline]
        fn gt(&self, other: &&B) -> bool {
            PartialOrd::gt(*self, *other)
        }
        #[inline]
        fn ge(&self, other: &&B) -> bool {
            PartialOrd::ge(*self, *other)
        }
        #[inline]
        fn __chaining_less(&self, other: &&B) -> ControlFlow<bool> {
            PartialOrd::__chaining_less(*self, *other)
        }
        #[inline]
        fn __chaining_greater(&self, other: &&B) -> ControlFlow<bool> {
            PartialOrd::__chaining_greater(*self, *other)
        }
    }
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl<A: PointeeSized> Ord for &A
    where
        A: [const] Ord,
    {
        #[inline]
        fn cmp(&self, other: &Self) -> Ordering {
            Ord::cmp(*self, *other)
        }
    }
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl<A: PointeeSized> Eq for &A where A: [const] Eq {}

    // &mut pointers

    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl<A: PointeeSized, B: PointeeSized> PartialEq<&mut B> for &mut A
    where
        A: [const] PartialEq<B>,
    {
        #[inline]
        fn eq(&self, other: &&mut B) -> bool {
            PartialEq::eq(*self, *other)
        }
        #[inline]
        fn ne(&self, other: &&mut B) -> bool {
            PartialEq::ne(*self, *other)
        }
    }
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl<A: PointeeSized, B: PointeeSized> PartialOrd<&mut B> for &mut A
    where
        A: [const] PartialOrd<B>,
    {
        #[inline]
        fn partial_cmp(&self, other: &&mut B) -> Option<Ordering> {
            PartialOrd::partial_cmp(*self, *other)
        }
        #[inline]
        fn lt(&self, other: &&mut B) -> bool {
            PartialOrd::lt(*self, *other)
        }
        #[inline]
        fn le(&self, other: &&mut B) -> bool {
            PartialOrd::le(*self, *other)
        }
        #[inline]
        fn gt(&self, other: &&mut B) -> bool {
            PartialOrd::gt(*self, *other)
        }
        #[inline]
        fn ge(&self, other: &&mut B) -> bool {
            PartialOrd::ge(*self, *other)
        }
        #[inline]
        fn __chaining_less(&self, other: &&mut B) -> ControlFlow<bool> {
            PartialOrd::__chaining_less(*self, *other)
        }
        #[inline]
        fn __chaining_greater(&self, other: &&mut B) -> ControlFlow<bool> {
            PartialOrd::__chaining_greater(*self, *other)
        }
    }
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl<A: PointeeSized> Ord for &mut A
    where
        A: [const] Ord,
    {
        #[inline]
        fn cmp(&self, other: &Self) -> Ordering {
            Ord::cmp(*self, *other)
        }
    }
    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl<A: PointeeSized> Eq for &mut A where A: [const] Eq {}

    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl<A: PointeeSized, B: PointeeSized> PartialEq<&mut B> for &A
    where
        A: [const] PartialEq<B>,
    {
        #[inline]
        fn eq(&self, other: &&mut B) -> bool {
            PartialEq::eq(*self, *other)
        }
        #[inline]
        fn ne(&self, other: &&mut B) -> bool {
            PartialEq::ne(*self, *other)
        }
    }

    #[stable(feature = "rust1", since = "1.0.0")]
    #[rustc_const_unstable(feature = "const_cmp", issue = "143800")]
    const impl<A: PointeeSized, B: PointeeSized> PartialEq<&B> for &mut A
    where
        A: [const] PartialEq<B>,
    {
        #[inline]
        fn eq(&self, other: &&B) -> bool {
            PartialEq::eq(*self, *other)
        }
        #[inline]
        fn ne(&self, other: &&B) -> bool {
            PartialEq::ne(*self, *other)
        }
    }
}
