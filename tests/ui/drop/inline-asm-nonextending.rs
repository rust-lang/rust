//! Regression test for <https://github.com/rust-lang/rust/pull/165229#issuecomment-7370617957>:
//! inline asm does not propagate temporary lifetime extension.
//@ revisions: aarch64_2021 x86_64_2021 aarch64_2024 x86_64_2024
//@ needs-asm-support
//@[aarch64_2021] only-aarch64
//@[aarch64_2024] only-aarch64
//@[x86_64_2021] only-x86_64
//@[x86_64_2024] only-x86_64
//@[aarch64_2021] edition: 2021
//@[x86_64_2021] edition: 2021
//@[aarch64_2024] edition: 2024
//@[x86_64_2024] edition: 2024
//@ run-pass
#![feature(super_let)]

use std::cell::RefCell;

fn main() {
    assert_drop_order(0..=2, |e| {
        // In all revisions, `_x` is dropped by the end of the statement.
        let ((), ()) = (
            unsafe {
                cfg_select! {
                    aarch64_2021 => std::arch::asm!("b {}", label {
                        super let _x = e.log(1);
                    }),

                    x86_64_2021 => std::arch::asm!("jmp {}", label {
                        super let _x = e.log(1);
                    }),

                    aarch64_2024 => std::arch::asm!("b {}", label {
                        super let _x = e.log(0);
                    }),

                    x86_64_2024 => std::arch::asm!("jmp {}", label {
                        super let _x = e.log(0);
                    }),
                }
            },
            drop(e.log(
                cfg_select! {
                    any(aarch64_2021, x86_64_2021) => 0,

                    any(aarch64_2024, x86_64_2024) => 1,
                }
            )),
        );

        e.log(2);
    });
}

struct DropOrder(RefCell<Vec<u64>>);
struct LogDrop<'o>(&'o DropOrder, u64);

impl DropOrder {
    fn log(&self, n: u64) -> LogDrop<'_> {
        LogDrop(self, n)
    }
    fn push(&self, n: u64) {
        self.0.borrow_mut().push(n);
    }
}

impl<'o> Drop for LogDrop<'o> {
    fn drop(&mut self) {
        self.0.push(self.1);
    }
}

#[track_caller]
fn assert_drop_order(
    ex: impl IntoIterator<Item = u64>,
    f: impl Fn(&DropOrder),
) {
    let order = DropOrder(RefCell::new(Vec::new()));
    f(&order);
    let order = order.0.into_inner();
    let expected: Vec<u64> = ex.into_iter().collect();
    assert_eq!(order, expected);
}
