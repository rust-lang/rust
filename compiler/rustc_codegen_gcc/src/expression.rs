//! Operations on GCC values.
//! This module exists because GCC copies the whole expression at every use of an `RValue`: using the
//! result of each operation twice in the next one makes the code grow exponentially. Its methods
//! store the results in temporaries to prevent this. Operations on integer constants are not stored:
//! GCC folds them, and some of its builtins only accept constants.

use gccjit::{BinaryOp, ComparisonOp, Location, RValue, ToRValue, Type, UnaryOp};

use crate::builder::Builder;
use crate::context::CodegenCx;

impl<'gcc, 'tcx> CodegenCx<'gcc, 'tcx> {
    /// Records that GCC folds `constant`, so that the operations using it do not need to be stored.
    /// This method must stay private: recording a value that GCC does not fold can make the code
    /// grow exponentially.
    fn remember_integer_constant(&self, constant: RValue<'gcc>) -> RValue<'gcc> {
        self.integer_constants.borrow_mut().insert(constant);
        constant
    }

    /// `zero` and `one` also create floats and vectors, which are not recorded.
    fn remember_if_integer(&self, constant: RValue<'gcc>) -> RValue<'gcc> {
        if self.is_native_int_type_or_bool(constant.get_type()) {
            return self.remember_integer_constant(constant);
        }
        constant
    }

    pub fn new_rvalue_from_int(&self, typ: Type<'gcc>, value: i32) -> RValue<'gcc> {
        #[expect(clippy::disallowed_methods, reason = "this wrapper records the constant")]
        let constant = self.context.new_rvalue_from_int(typ, value);
        self.remember_if_integer(constant)
    }

    pub fn new_rvalue_from_long(&self, typ: Type<'gcc>, value: i64) -> RValue<'gcc> {
        #[expect(clippy::disallowed_methods, reason = "this wrapper records the constant")]
        let constant = self.context.new_rvalue_from_long(typ, value);
        self.remember_if_integer(constant)
    }

    pub fn new_rvalue_zero(&self, typ: Type<'gcc>) -> RValue<'gcc> {
        #[expect(clippy::disallowed_methods, reason = "this wrapper records the constant")]
        let constant = self.context.new_rvalue_zero(typ);
        self.remember_if_integer(constant)
    }

    pub fn new_rvalue_one(&self, typ: Type<'gcc>) -> RValue<'gcc> {
        #[expect(clippy::disallowed_methods, reason = "this wrapper records the constant")]
        let constant = self.context.new_rvalue_one(typ);
        self.remember_if_integer(constant)
    }

    /// GCC folds these operations into one constant.
    // FIXME(antoyo): libgccjit cannot create 128-bit values yet.
    pub fn new_rvalue_from_u128(&self, typ: Type<'gcc>, value: u128) -> RValue<'gcc> {
        let low = self.new_rvalue_from_long(self.u64_type, value as u64 as i64);
        let low = self.new_cast(None, low, typ);
        let high = (value >> 64) as u64 as i64;
        if high == 0 {
            return low;
        }
        let high = self.new_rvalue_from_long(typ, high);
        let sixty_four = self.new_rvalue_from_long(typ, 64);
        #[expect(
            clippy::disallowed_methods,
            reason = "GCC folds this operation, since its operands are constants"
        )]
        let high = self.context.new_binary_op(None, BinaryOp::LShift, typ, high, sixty_four);
        #[expect(
            clippy::disallowed_methods,
            reason = "GCC folds this operation, since its operands are constants"
        )]
        let constant = self.context.new_binary_op(None, BinaryOp::BitwiseOr, typ, high, low);
        self.remember_integer_constant(constant)
    }

    fn is_integer_constant(&self, value: RValue<'gcc>) -> bool {
        self.integer_constants.borrow().contains(&value)
    }

    /// The result is not stored, since a cast uses its operand only once.
    pub fn new_cast(
        &self,
        location: Option<Location<'gcc>>,
        value: impl ToRValue<'gcc>,
        typ: Type<'gcc>,
    ) -> RValue<'gcc> {
        let value = value.to_rvalue();
        #[expect(
            clippy::disallowed_methods,
            reason = "this wrapper records the casts of constants"
        )]
        let result = self.context.new_cast(location, value, typ);
        if self.is_integer_constant(value) && self.is_native_int_type_or_bool(typ) {
            return self.remember_integer_constant(result);
        }
        result
    }

    /// The result is not stored, since a bitcast uses its operand only once.
    pub fn new_bitcast(
        &self,
        location: Option<Location<'gcc>>,
        value: impl ToRValue<'gcc>,
        typ: Type<'gcc>,
    ) -> RValue<'gcc> {
        let value = value.to_rvalue();
        // GCC folds the casts of constants, but not their bitcasts.
        if self.is_integer_constant(value)
            && self.is_native_int_type(typ)
            && value.get_type().get_size() == typ.get_size()
        {
            return self.new_cast(location, value, typ);
        }
        #[expect(
            clippy::disallowed_methods,
            reason = "this wrapper keeps the bitcasts of constants constant"
        )]
        let result = self.context.new_bitcast(location, value, typ);
        result
    }
}

impl<'a, 'gcc, 'tcx> Builder<'a, 'gcc, 'tcx> {
    pub fn new_unary_op(
        &self,
        location: Option<Location<'gcc>>,
        operation: UnaryOp,
        typ: Type<'gcc>,
        operand: RValue<'gcc>,
    ) -> RValue<'gcc> {
        #[expect(clippy::disallowed_methods, reason = "this wrapper stores the result")]
        let result = self.context.new_unary_op(location, operation, typ, operand);
        self.store_unless_constant(result, &[operand])
    }

    pub fn new_binary_op(
        &self,
        location: Option<Location<'gcc>>,
        operation: BinaryOp,
        typ: Type<'gcc>,
        left: RValue<'gcc>,
        right: RValue<'gcc>,
    ) -> RValue<'gcc> {
        let right = match operation {
            BinaryOp::LShift | BinaryOp::RShift => self.mask_constant_shift_amount(left, right),
            _ => right,
        };
        #[expect(clippy::disallowed_methods, reason = "this wrapper stores the result")]
        let result = self.context.new_binary_op(location, operation, typ, left, right);
        match operation {
            // GCC does not fold a division by zero.
            BinaryOp::Divide | BinaryOp::Modulo => self.assign_to_var(result),
            _ => self.store_unless_constant(result, &[left, right]),
        }
    }

    /// GCC does not fold a shift by a negative amount. Masking the amount is safe, since executing
    /// such a shift is undefined behavior.
    fn mask_constant_shift_amount(
        &self,
        value: RValue<'gcc>,
        amount: RValue<'gcc>,
    ) -> RValue<'gcc> {
        if !self.is_integer_constant(value) || !self.is_integer_constant(amount) {
            return amount;
        }
        let typ = amount.get_type();
        let mask = self.new_rvalue_from_long(typ, self.gcc_int_width(value.get_type()) as i64 - 1);
        #[expect(
            clippy::disallowed_methods,
            reason = "GCC folds this operation, since its operands are constants"
        )]
        let masked = self.context.new_binary_op(None, BinaryOp::BitwiseAnd, typ, amount, mask);
        self.remember_integer_constant(masked)
    }

    pub fn new_comparison(
        &self,
        location: Option<Location<'gcc>>,
        operation: ComparisonOp,
        left: RValue<'gcc>,
        right: RValue<'gcc>,
    ) -> RValue<'gcc> {
        #[expect(clippy::disallowed_methods, reason = "this wrapper stores the result")]
        let result = self.context.new_comparison(location, operation, left, right);
        self.store_unless_constant(result, &[left, right])
    }

    fn store_unless_constant(
        &self,
        result: RValue<'gcc>,
        operands: &[RValue<'gcc>],
    ) -> RValue<'gcc> {
        if self.is_native_int_type_or_bool(result.get_type())
            && operands.iter().all(|operand| self.is_integer_constant(*operand))
        {
            self.remember_integer_constant(result)
        } else {
            self.assign_to_var(result)
        }
    }

    /// Evaluates `value` at this point of the program, once, however many times the result is used.
    // GCC doesn't like deeply nested expressions.
    // By assigning intermediate expressions to a variable, this allow us to avoid deeply nested
    // expressions and GCC will use much less RAM.
    pub fn assign_to_var(&self, value: RValue<'gcc>) -> RValue<'gcc> {
        let variable = self.new_temp(self.current_func(), self.location, value.get_type());
        self.block.add_assignment(self.location, variable, value);
        variable.to_rvalue()
    }
}
