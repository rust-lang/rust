//@ run-pass
use std::cell::RefCell;

struct Item<'a>(u8, &'a RefCell<Vec<u8>>);

impl Drop for Item<'_> {
    fn drop(&mut self) {
        self.1.borrow_mut().push(self.0);
    }
}

fn main() {
    let log = RefCell::new(Vec::new());
    {
        let [a, .., b, c] = [Item(1, &log), Item(2, &log), Item(3, &log)];
        assert_eq!((a.0, b.0, c.0), (1, 2, 3));
    }
    assert_eq!(log.into_inner(), [3, 2, 1]);
}
