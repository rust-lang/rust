//! Fixed-register AMX tile intrinsics.
//!
//! GCC has no tile register class or builtins for these; its own `amx*intrin.h` headers emit
//! them as inline asm, so we do the same.

use gccjit::{RValue, ToRValue};
use rustc_codegen_ssa::mir::operand::OperandRef;
use rustc_codegen_ssa::traits::{BuilderMethods, LayoutTypeCodegenMethods};
use rustc_data_structures::smallvec::SmallVec;
use rustc_middle::ty::layout::TyAndLayout;

use crate::builder::Builder;

struct TileAsm {
    template: &'static str,
    operands: &'static [Operand],
    effect: Effect,
}

#[derive(Clone, Copy)]
enum Operand {
    Constant,
    Register,
    /// Byte distance between consecutive tile rows in memory (the SIB index operand).
    Stride,
}

impl Operand {
    /// Returns the GCC inline-asm input constraint for this operand.
    fn constraint(self) -> &'static str {
        match self {
            Operand::Constant => "i",
            Operand::Register => "r",
            // Use INDEX_REGS instead of "r" because %rsp cannot be a SIB index register.
            Operand::Stride => "l",
        }
    }
}

/// Side effect and result kind of a tile instruction, beyond updating tile registers.
enum Effect {
    /// Only reads or writes tile registers (no memory access, no vector output).
    TileOnly,
    /// Loads from or stores to memory via the base and stride operands (needs a memory clobber).
    Memory,
    /// Returns a ZMM vector (output operand `%0`; inputs start at `%1`).
    Vector,
}

fn tile_asm(name: &str) -> Option<TileAsm> {
    macro_rules! tile_load {
        ($mnemonic:literal) => {
            TileAsm {
                template: concat!($mnemonic, " {(%1,%2,1), %%tmm%c0|tmm%c0, [%1+%2*1]}"),
                operands: &[Operand::Constant, Operand::Register, Operand::Stride],
                effect: Effect::Memory,
            }
        };
    }

    macro_rules! tile_dot_product {
        ($mnemonic:literal) => {
            TileAsm {
                template: concat!(
                    $mnemonic,
                    " {%%tmm%c2, %%tmm%c1, %%tmm%c0|tmm%c0, tmm%c1, tmm%c2}"
                ),
                operands: &[Operand::Constant, Operand::Constant, Operand::Constant],
                effect: Effect::TileOnly,
            }
        };
    }

    macro_rules! tile_row {
        ($mnemonic:literal, register) => {
            tile_row!($mnemonic, Operand::Register)
        };
        ($mnemonic:literal, immediate) => {
            tile_row!($mnemonic, Operand::Constant)
        };
        ($mnemonic:literal, $row:expr) => {
            TileAsm {
                template: concat!($mnemonic, " {%2, %%tmm%c1, %0|%0, tmm%c1, %2}"),
                operands: &[Operand::Constant, $row],
                effect: Effect::Vector,
            }
        };
    }

    Some(match name {
        "llvm.x86.tileloadd64" => tile_load!("tileloadd"),
        "llvm.x86.tileloaddt164" => tile_load!("tileloaddt1"),
        "llvm.x86.tileloaddrs64" => tile_load!("tileloaddrs"),
        "llvm.x86.tileloaddrst164" => tile_load!("tileloaddrst1"),
        "llvm.x86.tilestored64" => TileAsm {
            template: "tilestored {%%tmm%c0, (%1,%2,1)|[%1+%2*1], tmm%c0}",
            operands: &[Operand::Constant, Operand::Register, Operand::Stride],
            effect: Effect::Memory,
        },
        "llvm.x86.tilezero" => TileAsm {
            template: "tilezero {%%tmm%c0|tmm%c0}",
            operands: &[Operand::Constant],
            effect: Effect::TileOnly,
        },
        "llvm.x86.tilerelease" => {
            TileAsm { template: "tilerelease", operands: &[], effect: Effect::TileOnly }
        }
        "llvm.x86.tdpbf16ps" => tile_dot_product!("tdpbf16ps"),
        "llvm.x86.tdpbssd" => tile_dot_product!("tdpbssd"),
        "llvm.x86.tdpbsud" => tile_dot_product!("tdpbsud"),
        "llvm.x86.tdpbusd" => tile_dot_product!("tdpbusd"),
        "llvm.x86.tdpbuud" => tile_dot_product!("tdpbuud"),
        "llvm.x86.tdpfp16ps" => tile_dot_product!("tdpfp16ps"),
        "llvm.x86.tcmmimfp16ps" => tile_dot_product!("tcmmimfp16ps"),
        "llvm.x86.tcmmrlfp16ps" => tile_dot_product!("tcmmrlfp16ps"),
        "llvm.x86.tdpbf8ps" => tile_dot_product!("tdpbf8ps"),
        "llvm.x86.tdpbhf8ps" => tile_dot_product!("tdpbhf8ps"),
        "llvm.x86.tdphbf8ps" => tile_dot_product!("tdphbf8ps"),
        "llvm.x86.tdphf8ps" => tile_dot_product!("tdphf8ps"),
        "llvm.x86.tilemovrow" => tile_row!("tilemovrow", register),
        "llvm.x86.tilemovrowi" => tile_row!("tilemovrow", immediate),
        "llvm.x86.tcvtrowd2ps" => tile_row!("tcvtrowd2ps", register),
        "llvm.x86.tcvtrowd2psi" => tile_row!("tcvtrowd2ps", immediate),
        "llvm.x86.tcvtrowps2phh" => tile_row!("tcvtrowps2phh", register),
        "llvm.x86.tcvtrowps2phhi" => tile_row!("tcvtrowps2phh", immediate),
        "llvm.x86.tcvtrowps2phl" => tile_row!("tcvtrowps2phl", register),
        "llvm.x86.tcvtrowps2phli" => tile_row!("tcvtrowps2phl", immediate),
        "llvm.x86.tcvtrowps2bf16h" => tile_row!("tcvtrowps2bf16h", register),
        "llvm.x86.tcvtrowps2bf16hi" => tile_row!("tcvtrowps2bf16h", immediate),
        "llvm.x86.tcvtrowps2bf16l" => tile_row!("tcvtrowps2bf16l", register),
        "llvm.x86.tcvtrowps2bf16li" => tile_row!("tcvtrowps2bf16l", immediate),
        _ => return None,
    })
}

/// Lower AMX operations whose tile operands name registers, not SSA values.
pub(super) fn codegen_tile_intrinsic<'a, 'gcc, 'tcx>(
    builder: &Builder<'a, 'gcc, 'tcx>,
    name: &str,
    arguments: &[OperandRef<'tcx, RValue<'gcc>>],
    return_layout: TyAndLayout<'tcx>,
) -> Option<RValue<'gcc>> {
    let TileAsm { template, operands, effect } = tile_asm(name)?;

    // Create all operands (temp output and casts) before the asm statement: libgccjit replays
    // objects in creation order and segfaults if the asm references something created later.
    let result = match effect {
        Effect::Vector => {
            let return_type = builder.backend_type(return_layout);
            Some(builder.new_temp(builder.current_func(), builder.location, return_type))
        }
        Effect::TileOnly | Effect::Memory => None,
    };
    assert_eq!(arguments.len(), operands.len(), "unexpected signature for `{name}`");
    let inputs: SmallVec<[_; 3]> = arguments
        .iter()
        .zip(operands)
        .map(|(argument, &operand)| match operand {
            Operand::Constant | Operand::Register => argument.immediate(),
            // Match the base pointer width: LLVM passes stride as i64 even on x32 (32-bit
            // pointers), and gas rejects mixed-width SIB operands like [edi+rsi*1].
            Operand::Stride => {
                builder.context.new_cast(builder.location, argument.immediate(), builder.usize_type)
            }
        })
        .collect();

    let asm = builder.llbb().add_extended_asm(builder.location, template);
    // GCC doesn't model tile registers, so without volatile it can reorder, drop, or CSE
    // tile instructions (e.g. merging two row reads across a tile write).
    asm.set_volatile_flag(true);
    if let Some(result) = result {
        asm.add_output_operand(None, "=v", result);
    }
    for (operand, input) in operands.iter().zip(inputs) {
        asm.add_input_operand(None, operand.constraint(), input);
    }
    match effect {
        Effect::Memory => {
            // Base and stride are passed in registers and the accessed extent depends on tilecfg,
            // so GCC needs a memory clobber to preserve stores before loads and reloads after
            // stores.
            asm.add_clobber("memory");
        }
        Effect::TileOnly | Effect::Vector => {}
    }

    Some(match result {
        Some(result) => result.to_rvalue(),
        // Dummy return value for void intrinsics, matching Builder::call.
        None => builder.context.new_rvalue_zero(builder.isize_type),
    })
}
