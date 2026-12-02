//@ revisions: x86_64 aarch64
//@[x86_64] only-x86_64-unknown-linux-gnu
//@[aarch64] only-aarch64-unknown-linux-gnu
//@ assembly-output: emit-asm
//@ compile-flags: -O -Cdebug-assertions=no

#![crate_type = "lib"]
#![no_std]

// Keep ASCII on the fall-through path.
// Newline searches only need the width of a multibyte character.
// CHECK-LABEL: forward_find:
// x86_64: [[LOOP:\.LBB[0-9_]+]]:
// x86_64: js [[MULTI:\.LBB[0-9_]+]]
// x86_64-NEXT: cmpb $10,
// x86_64-NOT: jmp
// x86_64: jne [[LOOP]]
// x86_64: [[MULTI]]:
// x86_64-NOT: {{shll|sall|orl}}
// x86_64: .Lfunc_end
// aarch64: [[LOOP:\.LBB[0-9_]+]]:
// aarch64: tbnz {{w[0-9]+}}, #{{7|31}}, [[MULTI:\.LBB[0-9_]+]]
// aarch64-NEXT: cmp {{w[0-9]+}}, #10
// aarch64-NOT: b {{\.LBB}}
// aarch64: b.ne [[LOOP]]
// aarch64: [[MULTI]]:
// aarch64-NOT: {{orr|bfi|lsl}}
// aarch64: .Lfunc_end
#[no_mangle]
pub fn forward_find(s: &str) -> u32 {
    let mut column = 1;
    for c in s.chars() {
        if c == '\n' {
            break;
        }
        column += 1;
    }
    column
}

// CHECK-LABEL: forward_sum:
// x86_64: [[LOOP:\.LBB[0-9_]+]]:
// x86_64: js [[MULTI:\.LBB[0-9_]+]]
// x86_64-NOT: jmp
// x86_64: addl
// x86_64-NOT: jmp
// x86_64: jne [[LOOP]]
// x86_64: [[MULTI]]:
// x86_64: {{shll|sall}} $6,
// aarch64: [[LOOP:\.LBB[0-9_]+]]:
// aarch64: tbnz {{w[0-9]+}}, #{{7|31}}, [[MULTI:\.LBB[0-9_]+]]
// aarch64-NOT: b {{\.LBB}}
// aarch64: add w
// aarch64-NOT: b {{\.LBB}}
// aarch64: b.ne [[LOOP]]
// aarch64: [[MULTI]]:
// aarch64: {{orr .*lsl #6|bfi .*#6}}
#[no_mangle]
pub fn forward_sum(s: &str) -> u32 {
    s.chars().map(u32::from).sum()
}

// CHECK-LABEL: reverse_find:
// x86_64: [[LOOP:\.LBB[0-9_]+]]:
// x86_64: js [[MULTI:\.LBB[0-9_]+]]
// x86_64-NEXT: cmpb $10,
// x86_64-NOT: jmp
// x86_64: jne [[LOOP]]
// x86_64: [[MULTI]]:
// x86_64-NOT: {{shll|sall|orl}}
// x86_64: .Lfunc_end
// aarch64: [[LOOP:\.LBB[0-9_]+]]:
// aarch64: tbnz {{w[0-9]+}}, #{{7|31}}, [[MULTI:\.LBB[0-9_]+]]
// aarch64-NEXT: cmp {{w[0-9]+}}, #10
// aarch64-NOT: b {{\.LBB}}
// aarch64: b.ne [[LOOP]]
// aarch64: [[MULTI]]:
// aarch64-NOT: {{orr|bfi|lsl}}
// aarch64: .Lfunc_end
#[no_mangle]
pub fn reverse_find(s: &str) -> u32 {
    let mut column = 1;
    for c in s.chars().rev() {
        if c == '\n' {
            break;
        }
        column += 1;
    }
    column
}

// CHECK-LABEL: reverse_sum:
// x86_64: [[LOOP:\.LBB[0-9_]+]]:
// x86_64: js [[MULTI:\.LBB[0-9_]+]]
// x86_64-NOT: jmp
// x86_64: addl
// x86_64-NOT: jmp
// x86_64: jne [[LOOP]]
// x86_64: [[MULTI]]:
// x86_64: {{shll|sall}} $6,
// aarch64: [[LOOP:\.LBB[0-9_]+]]:
// aarch64: tbnz {{w[0-9]+}}, #{{7|31}}, [[MULTI:\.LBB[0-9_]+]]
// aarch64-NOT: b {{\.LBB}}
// aarch64: add w
// aarch64-NOT: b {{\.LBB}}
// aarch64: b.ne [[LOOP]]
// aarch64: [[MULTI]]:
// aarch64: {{orr .*lsl #6|bfi .*#6}}
#[no_mangle]
pub fn reverse_sum(s: &str) -> u32 {
    s.chars().rev().map(u32::from).sum()
}
