//@ test-mir-pass: ContractEquivBlocks
//@ compile-flags: -Zmir-enable-passes=+GVN
//! This pass contracts equivalent blocks
//! For a full description of the pass, see its original commit message and PR

// EMIT_MIR_FOR_EACH_PANIC_STRATEGY

fn returns_result() -> Result<(), ()> {
    Ok(())
}

// positive example: In scope_ends the two locals s and t are dropped at the end of the scope. But
// the function scope has 2 exits (the ? and the normal scope end). The drop of t is inside a larger
// block, but the drop of s gets its own block in both cases, leading to two identical blocks. Their
// source info points to the end of the scope, which is the same (the end of the function)

// EMIT_MIR contract_equiv_blocks.scope_ends.ContractEquivBlocks.diff

// CHECK-LABEL: fn scope_ends
// CHECK: drop(_1)
// CHECK-NEXT: }
// CHECK-NOT: drop(_1) -> [return: bb{{[0-9]+}}, unwind{{(:| unreachable)}}
fn scope_ends(s: String, t: String) -> Result<(), ()> {
    if s == "".to_string() {
        returns_result()?;
    }
    Ok(())
}

// positive example: each match arm's rhs gets a basic block. If they evaluate to the same constant,
// the blocks are the same. Note that the blocks will have differing spans, which is ignored

// EMIT_MIR contract_equiv_blocks.identical_match_arms.ContractEquivBlocks.diff

// CHECK-LABEL: fn identical_match_arms
// CHECK: _{{[0-9]+}} = const 0_u8;
// CHECK: }
// CHECK-NOT: _{{[0-9]+}} = const 0_u8;

fn identical_match_arms(x: u8) -> u8 {
    match x {
        0 => 0,
        _ => 0,
    }
}

// negative example: Call is not an allowed terminator, so these should not contract in this case

// EMIT_MIR contract_equiv_blocks.match_to_call.ContractEquivBlocks.diff

// CHECK-LABEL: fn match_to_call
// CHECK: _{{[0-9]+}} = returns_result()
// CHECK: }
// CHECK: _{{[0-9]+}} = returns_result()
fn match_to_call(x: u8) -> u8 {
    let _ = match x {
        0 => returns_result(),
        _ => returns_result(),
    };
    0
}
