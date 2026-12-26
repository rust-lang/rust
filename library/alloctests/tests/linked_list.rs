use std::collections::LinkedList;

#[test]
fn test_hash() {
    use crate::hash;

    let mut x = LinkedList::new();
    let mut y = LinkedList::new();

    assert!(hash(&x) == hash(&y));

    x.push_back(1);
    x.push_back(2);
    x.push_back(3);

    y.push_front(3);
    y.push_front(2);
    y.push_front(1);

    assert!(hash(&x) == hash(&y));
}

#[test]
fn test_clone_from_takes_source_allocator() {
    use core::alloc::{AllocError, Allocator, Layout};
    use core::ptr::NonNull;
    use std::alloc::Global;

    // Non-zero-sized, so `clone_from` takes the non-ZST path,
    // and the id lets us tell the two allocators apart.
    #[derive(Clone, Debug, PartialEq)]
    struct IdAlloc(u8);

    unsafe impl Allocator for IdAlloc {
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            Global.allocate(layout)
        }

        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            unsafe { Global.deallocate(ptr, layout) }
        }
    }

    let mut a = LinkedList::new_in(IdAlloc(1));
    a.push_back(1);
    let mut b = LinkedList::new_in(IdAlloc(2));
    b.extend([2, 3, 4]);

    a.clone_from(&b);

    assert!(a.iter().eq(b.iter()));
    assert_eq!(a.allocator(), &IdAlloc(2));
}
