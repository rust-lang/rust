use crate::marker::{Destruct, PhantomData};
use crate::mem::{ManuallyDrop, SizedTypeProperties, conjure_zst, transmute};
use crate::ptr::{NonNull, drop_in_place, from_raw_parts_mut, without_provenance_mut};

impl<'l, 'f, T, U, F: FnMut(T) -> U> Drain<'l, 'f, T, F> {
    /// Creates a `Drain` that moves elements out of `array` one by one and passes them to `f`.
    ///
    /// As implemented, this can optimize better than iterators and can be used in `const`.
    /// It acts like a guard (taking logical ownership of `array`'s elements) and a callable
    /// iterator combined, without storing the array itself. Moved elements will not be dropped
    /// by `Drain`; any remaining elements are dropped when `Drain` is dropped.
    ///
    /// # Safety
    ///
    /// - The returned `Drain` (via `&mut Drain` calling `FnMut`/`FnOnce`) must be called at most
    ///   `N` times.
    /// - `array` must not be accessed or dropped after creating `Drain`, as `Drain` takes logical
    ///   ownership of its elements and will move them out or drop them in place.
    #[rustc_const_unstable(feature = "array_try_map", issue = "79711")]
    pub(super) const unsafe fn new<const N: usize>(
        array: &'l mut ManuallyDrop<[T; N]>,
        f: &'f mut F,
    ) -> Self {
        // Don't drop the array; transfer logical ownership of its elements to `Self`.
        let ptr: NonNull<T> = NonNull::from_mut(array).cast();
        let end_or_len = if T::IS_ZST {
            without_provenance_mut(N)
        } else {
            // SAFETY: `ptr` points to `[T; N]`, so adding `N` is in-bounds and
            // produces the one-past-the-end pointer of `array`.
            unsafe { ptr.as_ptr().add(N) }
        };
        Self { ptr, end_or_len, f, l: PhantomData }
    }
}

/// See [`Drain::new`]; this is our fake iterator.
#[unstable(feature = "array_try_map", issue = "79711")]
pub(super) struct Drain<'l, 'f, T, F> {
    // FIXME(const-hack): This is a slice::IterMut<'l>, replace when possible.
    /// The pointer to the next element to return, or the past-the-end location
    /// if the drainer is empty.
    ///
    /// This address will be used for all ZST elements, never changed.
    ptr: NonNull<T>,
    /// For non-ZSTs, the non-null pointer to the past-the-end element.
    /// For ZSTs, this is the number of unprocessed items.
    end_or_len: *mut T,

    f: &'f mut F,
    l: PhantomData<&'l mut [T]>,
}

#[rustc_const_unstable(feature = "array_try_map", issue = "79711")]
#[unstable(feature = "array_try_map", issue = "79711")]
const impl<T, U, F> FnOnce<(usize,)> for &mut Drain<'_, '_, T, F>
where
    F: [const] FnMut(T) -> U,
{
    type Output = U;

    /// This implementation is useless.
    extern "rust-call" fn call_once(mut self, args: (usize,)) -> Self::Output {
        self.call_mut(args)
    }
}

#[rustc_const_unstable(feature = "array_try_map", issue = "79711")]
#[unstable(feature = "array_try_map", issue = "79711")]
const impl<T, U, F> FnMut<(usize,)> for &mut Drain<'_, '_, T, F>
where
    F: [const] FnMut(T) -> U,
{
    // FIXME(const-hack): ideally this would be an unsafe fn `next()`, and to use it you would instead `|_| unsafe { drain.next() }`.
    extern "rust-call" fn call_mut(
        &mut self,
        (_ /* ignore argument */,): (usize,),
    ) -> Self::Output {
        if T::IS_ZST {
            #[expect(ptr_to_integer_transmute_in_consts)]
            // SAFETY:
            // This is equivalent to `self.end_or_len.addr()`, which is not
            // available in `const`. `self.end_or_len` doesn't have provenance,
            // so transmuting is fine.
            let len = unsafe { transmute::<*mut T, usize>(self.end_or_len) };
            // SAFETY:
            // The caller guarantees that this is never called more than `N` times
            // (see `Drain::new`), hence this cannot underflow.
            self.end_or_len = without_provenance_mut(unsafe { len.unchecked_sub(1) });
            // SAFETY: `T` is a ZST, and we logically own an initialized element from
            // the array since this is called at most `N` times (see `Drain::new`).
            (self.f)(unsafe { conjure_zst::<T>() })
        } else {
            // Increment before moving; if `f` panics, we drop the rest.
            let p = self.ptr;
            // SAFETY: The caller guarantees this is called at most `N` times
            // (see `Drain::new`), so `self.ptr` stays within or one-past-the-end of `array`.
            self.ptr = unsafe { self.ptr.add(1) };
            // SAFETY: `p` points to an initialized element that we logically own, and
            // `self.ptr` has already been advanced so it will not be read or dropped again.
            (self.f)(unsafe { p.read() })
        }
    }
}

#[rustc_const_unstable(feature = "array_try_map", issue = "79711")]
#[unstable(feature = "array_try_map", issue = "79711")]
const impl<T: [const] Destruct, F> Drop for Drain<'_, '_, T, F> {
    fn drop(&mut self) {
        let len = if T::IS_ZST {
            #[expect(ptr_to_integer_transmute_in_consts)]
            // SAFETY:
            // This is equivalent to `self.end_or_len.addr()`, which is not
            // available in `const`. `self.end_or_len` doesn't have provenance,
            // so transmuting is fine.
            unsafe {
                transmute::<*mut T, usize>(self.end_or_len)
            }
        } else {
            // SAFETY: `self.ptr` and `self.end_or_len` are derived from the same array
            // allocation, and by the safety contract of `Drain::new`,
            // `self.ptr <= self.end_or_len`.
            unsafe { self.end_or_len.offset_from_unsigned(self.ptr.as_ptr()) }
        };

        let slice = from_raw_parts_mut::<[T]>(self.ptr.as_ptr(), len);

        // SAFETY: By the type invariant, `slice` points to the remaining initialized elements
        // of the array that we logically own and have not yet moved out.
        unsafe { drop_in_place(slice) }
    }
}
