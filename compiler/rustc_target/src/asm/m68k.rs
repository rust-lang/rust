use std::fmt;

use rustc_span::Symbol;

use super::{InlineAsmArch, InlineAsmType, ModifierInfo};

def_reg_class! {
    M68k M68kInlineAsmRegClass {
        reg,
        reg_addr,
        reg_data,
    }
}

impl M68kInlineAsmRegClass {
    pub fn valid_modifiers(self, _arch: super::InlineAsmArch) -> &'static [char] {
        &[]
    }

    pub fn suggest_class(self, _arch: InlineAsmArch, _ty: InlineAsmType) -> Option<Self> {
        None
    }

    pub fn suggest_modifier(
        self,
        _arch: InlineAsmArch,
        _ty: InlineAsmType,
    ) -> Option<ModifierInfo> {
        None
    }

    pub fn default_modifier(self, _arch: InlineAsmArch) -> Option<ModifierInfo> {
        None
    }

    pub fn supported_types(
        self,
        _arch: InlineAsmArch,
    ) -> &'static [(InlineAsmType, Option<Symbol>)] {
        match self {
            Self::reg => types! { _: I16, I32; },
            Self::reg_data => types! { _: I8, I16, I32; },
            Self::reg_addr => types! { _: I16, I32; },
        }
    }
}

def_regs! {
    M68k M68kInlineAsmReg M68kInlineAsmRegClass {
        d0: reg_data, reg = ["d0"],
        d1: reg_data, reg = ["d1"],
        d2: reg_data, reg = ["d2"],
        d3: reg_data, reg = ["d3"],
        d4: reg_data, reg = ["d4"],
        d5: reg_data, reg = ["d5"],
        d6: reg_data, reg = ["d6"],
        d7: reg_data, reg = ["d7"],
        a0: reg_addr, reg = ["a0"],
        a1: reg_addr, reg = ["a1"],
        a2: reg_addr, reg = ["a2"],
        a3: reg_addr, reg = ["a3"],
        #error = ["a4"] =>
            "a4 is used internally by LLVM and cannot be used as an operand for inline asm",
        #error = ["a5", "bp"] =>
            "a5 is used internally by LLVM and cannot be used as an operand for inline asm",
        #error = ["a6", "fp"] =>
            "a6 is used internally by LLVM and cannot be used as an operand for inline asm",
        #error = ["a7", "sp", "usp", "ssp", "isp"] =>
            "the stack pointer cannot be used as an operand for inline asm",
    }
}

impl M68kInlineAsmReg {
    pub fn emit(
        self,
        out: &mut dyn fmt::Write,
        _arch: InlineAsmArch,
        _modifier: Option<char>,
    ) -> fmt::Result {
        out.write_str(self.name())
    }
}
