use std::alloc::Global;
use std::collections::BTreeMap;
use std::rc::Rc;

#[test]
fn btree_clone_does_not_leak_allocators_167847() {
    for n in [0usize, 11, 12, 69, 100, 1000] {
        let alloc = Rc::new(Global);
        let mut m = BTreeMap::new_in(alloc.clone());
        for i in 0..n {
            m.insert(i, i);
        }
        let c = m.clone();
        assert_eq!(c.len(), n);
        drop(c);
        drop(m);
        assert_eq!(Rc::strong_count(&alloc), 1);
    }
}

#[test]
fn test_append_keeps_allocators() {
    use core::alloc::{AllocError, Allocator, AllocatorClone, Layout};
    use core::ptr::NonNull;

    // Non-zero-sized, so `append` and `merge` take the non-ZST path,
    // and the id lets us tell the two allocators apart.
    #[derive(Debug, Clone, PartialEq)]
    struct AllocId(u8);

    unsafe impl Allocator for AllocId {
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            Global.allocate(layout)
        }

        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            unsafe { Global.deallocate(ptr, layout) }
        }
    }

    // Every `AllocId` forwards to `Global`, so clones are equivalent.
    unsafe impl AllocatorClone for AllocId {}

    // Appending into a non-empty map: `b` must keep its own allocator.
    let mut a = BTreeMap::new_in(AllocId(1));
    let mut b = BTreeMap::new_in(AllocId(2));
    a.insert(1, 10);
    b.insert(2, 20);

    a.append(&mut b);

    assert_eq!(a.len(), 2);
    assert_eq!(a.allocator(), &AllocId(1));
    assert_eq!(b.len(), 0);
    assert_eq!(b.allocator(), &AllocId(2));

    // Appending into an empty map: `merge` must not swap the allocators.
    let mut c = BTreeMap::new_in(AllocId(3));
    let mut d = BTreeMap::new_in(AllocId(4));
    d.insert(1, 10);
    d.insert(2, 20);

    c.append(&mut d);

    assert_eq!(c.len(), 2);
    assert_eq!(c.allocator(), &AllocId(3));
    assert_eq!(d.len(), 0);
    assert_eq!(d.allocator(), &AllocId(4));
}
