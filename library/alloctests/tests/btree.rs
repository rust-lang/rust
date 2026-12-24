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
