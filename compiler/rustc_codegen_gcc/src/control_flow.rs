//! Conditions and loops. The code of a branch only gets a builder that is already in the right
//! block, since an operation is computed in the current block of its builder.

use gccjit::RValue;
use rustc_codegen_ssa::traits::BuilderMethods;

use crate::builder::Builder;

#[expect(clippy::disallowed_methods)]
impl<'a, 'gcc, 'tcx> Builder<'a, 'gcc, 'tcx> {
    pub fn if_then(&mut self, condition: RValue<'gcc>, then: impl FnOnce(&mut Self)) {
        let function = self.current_func();
        let then_block = function.new_block("then");
        let after_block = function.new_block("after");
        self.llbb().end_with_conditional(self.location, condition, then_block, after_block);

        self.switch_to_block(then_block);
        then(self);
        self.llbb().end_with_jump(self.location, after_block);

        self.switch_to_block(after_block);
    }

    pub fn if_then_else(
        &mut self,
        condition: RValue<'gcc>,
        then: impl FnOnce(&mut Self),
        otherwise: impl FnOnce(&mut Self),
    ) {
        let function = self.current_func();
        let then_block = function.new_block("then");
        let else_block = function.new_block("else");
        let after_block = function.new_block("after");
        self.llbb().end_with_conditional(self.location, condition, then_block, else_block);

        self.switch_to_block(then_block);
        then(self);
        self.llbb().end_with_jump(self.location, after_block);

        self.switch_to_block(else_block);
        otherwise(self);
        self.llbb().end_with_jump(self.location, after_block);

        self.switch_to_block(after_block);
    }

    /// `condition` is a closure because it must be computed again before every iteration.
    pub fn while_loop(
        &mut self,
        condition: impl FnOnce(&mut Self) -> RValue<'gcc>,
        body: impl FnOnce(&mut Self),
    ) {
        let function = self.current_func();
        let condition_block = function.new_block("while");
        let body_block = function.new_block("while_body");
        let after_block = function.new_block("after_while");
        self.llbb().end_with_jump(self.location, condition_block);

        self.switch_to_block(condition_block);
        let condition = condition(self);
        self.llbb().end_with_conditional(self.location, condition, body_block, after_block);

        self.switch_to_block(body_block);
        body(self);
        self.llbb().end_with_jump(self.location, condition_block);

        self.switch_to_block(after_block);
    }

    /// Runs `body` until the condition that it returns is false.
    pub fn do_while(&mut self, body: impl FnOnce(&mut Self) -> RValue<'gcc>) {
        let function = self.current_func();
        let body_block = function.new_block("do_while");
        let after_block = function.new_block("after_do_while");
        self.llbb().end_with_jump(self.location, body_block);

        self.switch_to_block(body_block);
        let condition = body(self);
        self.llbb().end_with_conditional(self.location, condition, body_block, after_block);

        self.switch_to_block(after_block);
    }
}
