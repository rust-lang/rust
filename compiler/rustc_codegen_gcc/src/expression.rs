//! Operations on GCC values. GCC copies the whole expression at every use of an `RValue`, so results
//! are stored in a temporary, except constants, since GCC requires some operands to be immediates.

use gccjit::{BinaryOp, ComparisonOp, Location, RValue, ToRValue, Type, UnaryOp};

use crate::builder::Builder;
use crate::common::SignType;
use crate::context::CodegenCx;

/// How the values of an integer type are represented. A `bool` is an unsigned integer of 1 bit.
#[derive(Clone, Copy, PartialEq)]
struct IntegerFormat {
    width: u32,
    signed: bool,
}

/// An integer whose value is known while generating code.
#[derive(Clone, Copy)]
struct IntegerConstant {
    /// Extended to 128 bits according to the signedness of `format`.
    bits: u128,
    format: IntegerFormat,
}

impl IntegerConstant {
    /// Wraps `bits` to the width of `format`.
    fn new(bits: u128, format: IntegerFormat) -> Self {
        let unused_bits = 128 - format.width;
        let shifted = bits << unused_bits;
        let bits = if format.signed {
            (shifted as i128 >> unused_bits) as u128
        } else {
            shifted >> unused_bits
        };
        Self { bits, format }
    }

    fn unary_op(self, operation: UnaryOp) -> Option<Self> {
        let bits = match operation {
            UnaryOp::Minus => self.bits.wrapping_neg(),
            UnaryOp::BitwiseNegate => !self.bits,
            UnaryOp::LogicalNegate => (self.bits == 0) as u128,
            UnaryOp::Abs => return None,
        };
        Some(Self::new(bits, self.format))
    }

    /// Returns `None` for a shift that would overflow.
    fn shift_amount(self, amount: Self) -> Option<u32> {
        u32::try_from(amount.bits).ok().filter(|amount| *amount < self.format.width)
    }

    fn binary_op(self, operation: BinaryOp, other: Self) -> Option<Self> {
        let bits = match operation {
            BinaryOp::LShift => self.bits << self.shift_amount(other)?,
            BinaryOp::RShift if self.format.signed => {
                (self.bits as i128 >> self.shift_amount(other)?) as u128
            }
            BinaryOp::RShift => self.bits >> self.shift_amount(other)?,
            _ if self.format != other.format => return None,
            BinaryOp::Plus => self.bits.wrapping_add(other.bits),
            BinaryOp::Minus => self.bits.wrapping_sub(other.bits),
            BinaryOp::Mult => self.bits.wrapping_mul(other.bits),
            BinaryOp::BitwiseAnd => self.bits & other.bits,
            BinaryOp::BitwiseOr => self.bits | other.bits,
            BinaryOp::BitwiseXor => self.bits ^ other.bits,
            BinaryOp::Divide | BinaryOp::Modulo | BinaryOp::LogicalAnd | BinaryOp::LogicalOr => {
                return None;
            }
        };
        Some(Self::new(bits, self.format))
    }

    fn compare(self, operation: ComparisonOp, other: Self) -> Option<bool> {
        if self.format != other.format {
            return None;
        }
        let ordering = if self.format.signed {
            (self.bits as i128).cmp(&(other.bits as i128))
        } else {
            self.bits.cmp(&other.bits)
        };
        Some(match operation {
            ComparisonOp::Equals => ordering.is_eq(),
            ComparisonOp::NotEquals => ordering.is_ne(),
            ComparisonOp::LessThan => ordering.is_lt(),
            ComparisonOp::LessThanEquals => ordering.is_le(),
            ComparisonOp::GreaterThan => ordering.is_gt(),
            ComparisonOp::GreaterThanEquals => ordering.is_ge(),
        })
    }
}

impl<'gcc, 'tcx> CodegenCx<'gcc, 'tcx> {
    /// Returns `None` for the types that are not native integers.
    fn integer_format(&self, typ: Type<'gcc>) -> Option<IntegerFormat> {
        if typ.is_compatible_with(self.bool_type) {
            return Some(IntegerFormat { width: 1, signed: false });
        }
        if !self.is_native_int_type(typ) {
            return None;
        }
        Some(IntegerFormat { width: typ.get_size() * 8, signed: typ.is_signed(self) })
    }

    /// Records the value of a native integer, so that the operations using it are folded.
    pub fn remember_integer_constant(&self, constant: RValue<'gcc>, bits: u128) -> RValue<'gcc> {
        self.integer_constants.borrow_mut().insert(constant, bits);
        constant
    }

    fn known_integer_constant(&self, value: RValue<'gcc>) -> Option<IntegerConstant> {
        let bits = self.integer_constants.borrow().get(&value).copied()?;
        Some(IntegerConstant::new(bits, self.integer_format(value.get_type())?))
    }

    fn new_integer_constant(&self, typ: Type<'gcc>, constant: IntegerConstant) -> RValue<'gcc> {
        if constant.format.width > 64 {
            self.gcc_uint_big(typ, constant.bits)
        } else {
            self.gcc_int(typ, constant.bits as i64)
        }
    }

    /// The result is not stored, since a cast uses its operand only once.
    #[expect(clippy::disallowed_methods)]
    pub fn new_cast(
        &self,
        location: Option<Location<'gcc>>,
        value: impl ToRValue<'gcc>,
        typ: Type<'gcc>,
    ) -> RValue<'gcc> {
        let value = value.to_rvalue();
        if let Some(constant) = self.known_integer_constant(value)
            && let Some(format) = self.integer_format(typ)
        {
            // Converting to a boolean checks whether the value is zero instead of truncating it.
            let bits = if format.width == 1 { (constant.bits != 0) as u128 } else { constant.bits };
            return self.new_integer_constant(typ, IntegerConstant::new(bits, format));
        }
        self.context.new_cast(location, value, typ)
    }

    /// The result is not stored, since a bitcast uses its operand only once.
    #[expect(clippy::disallowed_methods)]
    pub fn new_bitcast(
        &self,
        location: Option<Location<'gcc>>,
        value: impl ToRValue<'gcc>,
        typ: Type<'gcc>,
    ) -> RValue<'gcc> {
        let value = value.to_rvalue();
        if let Some(constant) = self.known_integer_constant(value)
            && let Some(format) = self.integer_format(typ)
            && constant.format.width == format.width
        {
            return self.new_integer_constant(typ, IntegerConstant::new(constant.bits, format));
        }
        self.context.new_bitcast(location, value, typ)
    }
}

impl<'a, 'gcc, 'tcx> Builder<'a, 'gcc, 'tcx> {
    #[expect(clippy::disallowed_methods)]
    pub fn new_unary_op(
        &self,
        location: Option<Location<'gcc>>,
        operation: UnaryOp,
        typ: Type<'gcc>,
        operand: RValue<'gcc>,
    ) -> RValue<'gcc> {
        if let Some(constant) = self.known_integer_constant(operand)
            && self.integer_format(typ) == Some(constant.format)
            && let Some(result) = constant.unary_op(operation)
        {
            return self.new_integer_constant(typ, result);
        }
        self.assign_to_var(self.context.new_unary_op(location, operation, typ, operand))
    }

    #[expect(clippy::disallowed_methods)]
    pub fn new_binary_op(
        &self,
        location: Option<Location<'gcc>>,
        operation: BinaryOp,
        typ: Type<'gcc>,
        left: RValue<'gcc>,
        right: RValue<'gcc>,
    ) -> RValue<'gcc> {
        if let Some(left) = self.known_integer_constant(left)
            && let Some(right) = self.known_integer_constant(right)
            && self.integer_format(typ) == Some(left.format)
            && let Some(result) = left.binary_op(operation, right)
        {
            return self.new_integer_constant(typ, result);
        }
        self.assign_to_var(self.context.new_binary_op(location, operation, typ, left, right))
    }

    #[expect(clippy::disallowed_methods)]
    pub fn new_comparison(
        &self,
        location: Option<Location<'gcc>>,
        operation: ComparisonOp,
        left: RValue<'gcc>,
        right: RValue<'gcc>,
    ) -> RValue<'gcc> {
        if let Some(left) = self.known_integer_constant(left)
            && let Some(right) = self.known_integer_constant(right)
            && let Some(result) = left.compare(operation, right)
        {
            return self.gcc_int(self.bool_type, result as i64);
        }
        self.assign_to_var(self.context.new_comparison(location, operation, left, right))
    }

    /// Evaluates `value` at this point of the program, once, however many times the result is used.
    pub fn assign_to_var(&self, value: RValue<'gcc>) -> RValue<'gcc> {
        let variable = self.new_temp(self.current_func(), self.location, value.get_type());
        self.block.add_assignment(self.location, variable, value);
        variable.to_rvalue()
    }
}
