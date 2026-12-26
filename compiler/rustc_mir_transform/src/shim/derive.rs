use rustc_const_eval::interpret::Scalar;
use rustc_middle::middle::resolve::FakeDeriveMethod;
use rustc_middle::middle::resolve::FakeDeriveTrait::*;
use rustc_middle::ty::util::IntTypeExt;
use rustc_session::config::FmtDebug;

use super::*;

pub(crate) fn build<'tcx>(
    tcx: TyCtxt<'tcx>,
    id: DefId,
    method: &'tcx FakeDeriveMethod,
) -> Body<'tcx> {
    let env = ty::TypingEnv::post_analysis_no_rigid_aliases(tcx, id);
    let sig = tcx.instantiate_bound_regions_with_erased(
        tcx.fn_sig(id).instantiate_identity().skip_norm_wip(),
    );
    let sig = tcx.normalize_erasing_regions(env, Unnormalized::new_wip(sig));
    let self_ty =
        tcx.normalize_erasing_regions(env, tcx.type_of(method.impl_id).instantiate_identity());
    let ty::Adt(adt, args) = self_ty.kind() else { bug!() };
    let span = tcx.def_span(id);
    let mut b = Builder {
        tcx,
        env,
        method,
        adt,
        args,
        span,
        locals: local_decls_for_sig(&sig, span),
        blocks: IndexVec::new(),
        current: START_BLOCK,
        required_consts: Vec::new(),
    };
    b.block(TerminatorKind::Unreachable, false);
    b.generate();
    let mut body = runtime_body(MirSource::item(id), b.blocks, b.locals, sig.inputs().len(), span);
    body.set_required_consts(b.required_consts);
    body
}

struct Builder<'tcx> {
    tcx: TyCtxt<'tcx>,
    env: ty::TypingEnv<'tcx>,
    method: &'tcx FakeDeriveMethod,
    adt: ty::AdtDef<'tcx>,
    args: GenericArgs<'tcx>,
    span: Span,
    locals: IndexVec<Local, LocalDecl<'tcx>>,
    blocks: IndexVec<BasicBlock, BasicBlockData<'tcx>>,
    current: BasicBlock,
    required_consts: Vec<ConstOperand<'tcx>>,
}

impl<'tcx> Builder<'tcx> {
    fn block(&mut self, kind: TerminatorKind<'tcx>, cleanup: bool) -> BasicBlock {
        let term = Terminator { source_info: SourceInfo::outermost(self.span), kind };
        self.blocks.push(BasicBlockData::new(term, cleanup))
    }

    fn finish(&mut self, kind: TerminatorKind<'tcx>) {
        self.blocks[self.current].terminator.kind = kind;
    }

    fn local(&mut self, ty: Ty<'tcx>) -> Place<'tcx> {
        self.locals.push(LocalDecl::new(ty, self.span)).into()
    }

    fn assign(&mut self, dest: Place<'tcx>, value: Rvalue<'tcx>) {
        let kind = StatementKind::Assign(Box::new((dest, value)));
        self.blocks[self.current]
            .statements
            .push(Statement::new(SourceInfo::outermost(self.span), kind));
    }

    fn temp(&mut self, ty: Ty<'tcx>, value: Rvalue<'tcx>) -> Place<'tcx> {
        let dest = self.local(ty);
        self.assign(dest, value);
        dest
    }

    fn shared(&mut self, place: Place<'tcx>) -> Operand<'tcx> {
        let r = self.tcx.lifetimes.re_erased;
        let ty = Ty::new_imm_ref(self.tcx, r, place.ty(&self.locals, self.tcx).ty);
        Operand::Move(self.temp(ty, Rvalue::Ref(r, BorrowKind::Shared, place)))
    }

    fn input_deref(&self, n: usize) -> Place<'tcx> {
        self.tcx.mk_place_deref(Local::arg(n).into())
    }

    fn field(
        &mut self,
        arg: usize,
        variant: VariantIdx,
        field: FieldIdx,
        field_ty: Ty<'tcx>,
    ) -> Place<'tcx> {
        let mk_place =
            |elems| Place { local: Local::arg(arg), projection: self.tcx.mk_place_elems(elems) };
        let mut place = match self.adt.is_enum() {
            false => mk_place(&[PlaceElem::Deref, PlaceElem::Field(field, field_ty)]),
            true => mk_place(&[
                PlaceElem::Deref,
                PlaceElem::Downcast(Some(self.adt.variant(variant).name), variant),
                PlaceElem::Field(field, field_ty),
            ]),
        };
        if self.adt.repr().packed() {
            // WF requires Copy here. Never borrow an unaligned field.
            place = self.temp(field_ty, Rvalue::Use(Operand::Copy(place), WithRetag::Yes))
        };
        place
    }

    fn spanned<T>(&self, items: impl IntoIterator<Item = T>) -> Box<[Spanned<T>]> {
        let span = self.span;
        items.into_iter().map(|node| Spanned { node, span }).collect()
    }

    fn call(
        &mut self,
        id: DefId,
        generics: &[ty::GenericArg<'tcx>],
        args: Box<[Spanned<Operand<'tcx>>]>,
        destination: Place<'tcx>,
        unwind: UnwindAction,
    ) {
        let span = self.span;
        let next = self.block(TerminatorKind::Return, false);
        self.finish(TerminatorKind::Call {
            func: Operand::function_handle(self.tcx, id, generics, span),
            args,
            destination,
            target: Some(next),
            unwind,
            call_source: CallSource::Normal,
            fn_span: span,
        });
        self.current = next;
    }

    fn return_variant(&mut self, variant: LangItem, value: Operand<'tcx>) {
        let ty::Adt(adt, args) = self.locals[RETURN_PLACE].ty.kind() else { bug!() };
        let v = adt.variant_index_with_id(self.tcx.require_lang_item(variant, self.span));
        let kind = AggregateKind::Adt(adt.did(), v, args, None, None);
        self.assign(
            Place::return_place(),
            Rvalue::Aggregate(Box::new(kind), IndexVec::from_raw(vec![value])),
        );
        self.finish(TerminatorKind::Return);
    }

    fn generate(&mut self) {
        let data = self.method.impl_data(self.tcx);

        if self.method.trait_kind == Debug
            && self.tcx.sess.opts.unstable_opts.fmt_debug == FmtDebug::None
        {
            let unit = Operand::zero_sized_constant(self.tcx.types.unit, self.span);
            self.return_variant(LangItem::ResultOk, unit);
            return;
        }

        if let Some(cmp) = self.method.ord_cmp
            && self.adt.all_fields().next().is_some()
        {
            let ordering = self.local(self.tcx.ty_ordering_enum(self.span));
            let inputs = self.spanned([
                Operand::Copy(Local::arg(0).into()),
                Operand::Copy(Local::arg(1).into()),
            ]);
            let args = self.args;
            self.call(cmp, args.as_slice(), inputs, ordering, UnwindAction::Continue);
            self.return_variant(LangItem::OptionSome, Operand::Move(ordering));
            return;
        }

        if data.trivial_clone {
            self.assign(
                Place::return_place(),
                Rvalue::Use(Operand::Copy(self.input_deref(0)), WithRetag::Yes),
            );
            self.finish(TerminatorKind::Return);
            return;
        }

        if self.method.trait_kind == Default {
            let variant = if self.adt.is_enum() {
                self.adt.variant_index_with_id(data.default_variant.unwrap().to_def_id())
            } else {
                FIRST_VARIANT
            };
            self.variant(variant);
            return;
        }

        match self.adt.variants().len() {
            0 => return,
            1 => return self.variant(FIRST_VARIANT),
            _ => {}
        }

        let fieldless = self.adt.all_fields().next().is_none();
        let repr = self.adt.repr().discr_type().to_ty(self.tcx);
        let lhs = self.temp(repr, Rvalue::Discriminant(self.input_deref(0)));
        match self.method.trait_kind {
            PartialEq | Ord | PartialOrd => {
                let rhs = self.temp(repr, Rvalue::Discriminant(self.input_deref(1)));
                self.compare(repr, lhs, rhs);

                if fieldless {
                    self.finish(TerminatorKind::Return);
                    return;
                }

                self.continue_if_equal();
            }
            Hash => {
                self.hash(repr, lhs);
                if fieldless {
                    return;
                }
            }
            Clone | Debug => {}
            _ => unreachable!(),
        }

        let switch = self.current;
        let otherwise = self.block(TerminatorKind::Unreachable, false);
        let targets = self.adt.discriminants(self.tcx).map(|(variant, discr)| {
            let bb = self.block(TerminatorKind::Return, false);
            self.current = bb;
            self.variant(variant);
            (discr.val, bb)
        });
        let targets = SwitchTargets::new(targets, otherwise);
        self.current = switch;
        self.finish(TerminatorKind::SwitchInt { discr: Operand::Move(lhs), targets });
    }

    fn variant(&mut self, v: VariantIdx) {
        let tcx = self.tcx;
        let variant = self.adt.variant(v);
        let needs_values = matches!(self.method.trait_kind, Clone | Default | Debug);
        let mut values =
            IndexVec::with_capacity(if needs_values { variant.fields.len() } else { 0 });
        let mut unwind = UnwindAction::Continue;
        let ret = Place::return_place();

        for (i, field) in variant.fields.iter_enumerated() {
            let ty = tcx.normalize_erasing_regions(self.env, field.ty(tcx, self.args));
            let last = i.index() + 1 == variant.fields.len();
            match self.method.trait_kind {
                Clone | Default => {
                    let dest = self.local(ty);
                    if self.method.trait_kind == Default
                        && let Some(id) = field.value
                    {
                        let const_ = Const::from_unevaluated(tcx, id)
                            .instantiate(tcx, self.args)
                            .skip_norm_wip();
                        let value = ConstOperand { span: self.span, user_ty: None, const_ };
                        self.required_consts.push(value);
                        self.assign(
                            dest,
                            Rvalue::Use(Operand::Constant(Box::new(value)), WithRetag::Yes),
                        );
                    } else {
                        let args = if self.method.trait_kind == Clone {
                            let src = self.field(0, v, i, ty);
                            let value = self.shared(src);
                            self.spanned([value])
                        } else {
                            self.spanned([])
                        };
                        self.call(self.method.trait_method_id, &[ty.into()], args, dest, unwind);
                    }
                    values.push(Operand::Move(dest));

                    if !last && ty.needs_drop(tcx, self.env) {
                        // Only completed calls contribute a field to the cleanup chain.
                        let target = match unwind {
                            UnwindAction::Cleanup(bb) => bb,
                            _ => self.block(TerminatorKind::UnwindResume, true),
                        };
                        unwind = UnwindAction::Cleanup(self.block(
                            TerminatorKind::Drop {
                                place: dest,
                                target,
                                unwind: UnwindAction::Terminate(UnwindTerminateReason::InCleanup),
                                replace: false,
                                drop: None,
                            },
                            true,
                        ));
                    }
                }
                Hash => {
                    let src = self.field(0, v, i, ty);
                    self.hash(ty, src);
                }
                PartialEq | PartialOrd | Ord => {
                    let lhs = self.field(0, v, i, ty);
                    let rhs = self.field(1, v, i, ty);
                    self.compare(ty, lhs, rhs);
                    if !last {
                        self.continue_if_equal();
                    }
                }
                Debug if tcx.sess.opts.unstable_opts.fmt_debug == FmtDebug::Shallow => {}
                Debug => {
                    let src = self.field(0, v, i, ty);
                    let mut value = self.shared(src);
                    // Only the last field can be unsized.
                    if last {
                        let Operand::Move(place) = value else { bug!() };
                        value = self.shared(place);
                    }
                    values.push(value);
                }
                Copy | Eq | TrivialClone | StructuralPartialEq => unreachable!(),
            }
        }

        match self.method.trait_kind {
            Clone | Default => {
                let kind = AggregateKind::Adt(self.adt.did(), v, self.args, None, None);
                self.assign(ret, Rvalue::Aggregate(Box::new(kind), values));
            }
            Debug => self.debug(variant, values),
            PartialEq | PartialOrd | Ord if variant.fields.is_empty() => self.equal(),
            _ => {}
        }

        self.finish(TerminatorKind::Return);
    }

    fn hash(&mut self, ty: Ty<'tcx>, src: Place<'tcx>) {
        let state = Local::arg(1);
        let ty::Ref(_, h, _) = self.locals[state].ty.kind() else { bug!() };
        let value = self.shared(src);
        self.call(
            self.method.trait_method_id,
            &[ty.into(), h.into()],
            self.spanned([value, Operand::Copy(state.into())]),
            Place::return_place(),
            UnwindAction::Continue,
        );
    }

    fn compare(&mut self, ty: Ty<'tcx>, lhs: Place<'tcx>, rhs: Place<'tcx>) {
        let trait_kind = self.method.trait_kind;
        if ty.is_integral() || ty.is_char() || (trait_kind == PartialEq && ty.is_primitive()) {
            match trait_kind {
                PartialEq => self.assign(
                    Place::return_place(),
                    Rvalue::BinaryOp(BinOp::Eq, Box::new((Operand::Copy(lhs), Operand::Copy(rhs)))),
                ),
                Ord => self.assign(
                    Place::return_place(),
                    Rvalue::BinaryOp(
                        BinOp::Cmp,
                        Box::new((Operand::Copy(lhs), Operand::Copy(rhs))),
                    ),
                ),
                PartialOrd => {
                    let ordering = self.tcx.ty_ordering_enum(self.span);
                    let tmp = self.temp(
                        ordering,
                        Rvalue::BinaryOp(
                            BinOp::Cmp,
                            Box::new((Operand::Copy(lhs), Operand::Copy(rhs))),
                        ),
                    );
                    self.return_variant(LangItem::OptionSome, Operand::Move(tmp));
                }
                _ => unreachable!(),
            }
            return;
        }

        let args = [ty.into(), ty.into()];
        let count = if trait_kind == Ord { 1 } else { 2 };
        let inputs = [self.shared(lhs), self.shared(rhs)];
        let inputs = self.spanned(inputs);
        self.call(
            self.method.trait_method_id,
            &args[..count],
            inputs,
            Place::return_place(),
            UnwindAction::Continue,
        );
    }

    fn continue_if_equal(&mut self) {
        let compare_place = if self.method.trait_kind == PartialEq {
            Place::return_place()
        } else {
            self.temp(
                self.tcx.types.i8,
                Rvalue::Cast(
                    CastKind::Transmute,
                    Operand::Copy(Place::return_place()),
                    self.tcx.types.i8,
                ),
            )
        };

        let nonzero = self.block(TerminatorKind::Return, false);
        let zero = self.block(TerminatorKind::Return, false);
        self.finish(TerminatorKind::if_(Operand::Copy(compare_place), nonzero, zero));
        // `0 as bool == false` but `0 as Ordering == Equal` (and `0 as Option<Ordering> == Equal` thanks to niches).
        self.current = if self.method.trait_kind == PartialEq { nonzero } else { zero };
    }

    fn constant(&self, const_: Const<'tcx>) -> Operand<'tcx> {
        Operand::Constant(Box::new(ConstOperand { span: self.span, user_ty: None, const_ }))
    }

    fn equal(&mut self) {
        let ret = Place::return_place();
        let value = if self.method.trait_kind == PartialEq {
            Rvalue::Use(self.constant(Const::from_bool(self.tcx, true)), WithRetag::Yes)
        } else {
            // `0 as Ordering == Equal` (and `0 as Option<Ordering> == Equal` thanks to niches).
            let const_ = Const::from_scalar(self.tcx, Scalar::Int(0u8.into()), self.tcx.types.i8);
            let ret_ty = self.locals[RETURN_PLACE].ty;
            Rvalue::Cast(CastKind::Transmute, self.constant(const_), ret_ty)
        };
        self.assign(ret, value);
    }

    fn unsize(&mut self, src: Operand<'tcx>, ty: Ty<'tcx>) -> Operand<'tcx> {
        let kind = CastKind::PointerCoercion(
            ty::adjustment::PointerCoercion::Unsize,
            CoercionSource::Implicit,
        );
        Operand::Move(self.temp(ty, Rvalue::Cast(kind, src, ty)))
    }

    fn debug(&mut self, variant: &ty::VariantDef, fields: IndexVec<FieldIdx, Operand<'tcx>>) {
        let tcx = self.tcx;
        let r = tcx.lifetimes.re_erased;

        let helper = match fields.len() {
            0 => LangItem::FormatterWriteStr,
            1 => LangItem::DebugStructField1Finish,
            2 => LangItem::DebugStructField2Finish,
            3 => LangItem::DebugStructField3Finish,
            4 => LangItem::DebugStructField4Finish,
            5 => LangItem::DebugStructField5Finish,
            _ => LangItem::DebugStructFieldsFinish,
        };
        let helper_did = tcx.require_lang_item(helper, self.span);

        let name = {
            let mut names = variant.name.to_string();
            if variant.ctor.is_none() {
                for field in &variant.fields {
                    names.push(' ');
                    names.push_str(field.name.as_str());
                }
            }
            let alloc_id = tcx.allocate_bytes_dedup(names.as_bytes(), interpret::CTFE_ALLOC_SALT);
            let string = ConstValue::Slice { alloc_id, meta: names.len() as u64 };
            self.constant(Const::Val(string, Ty::new_imm_ref(tcx, r, tcx.types.str_)))
        };

        let formatter_args = tcx.mk_args(&[r.into()]);
        let formatter = Operand::Copy(Local::arg(1).into());
        let inputs = if fields.is_empty() {
            self.spanned([formatter, name])
        } else {
            let sig = tcx.instantiate_bound_regions_with_erased(
                tcx.fn_sig(helper_did).instantiate(tcx, formatter_args).skip_norm_wip(),
            );
            let target = sig.inputs()[2];
            if helper == LangItem::DebugStructFieldsFinish {
                let ty::Ref(_, slice, _) = target.kind() else { bug!() };
                let ty::Slice(elem) = slice.kind() else { bug!() };
                let array = Ty::new_array(tcx, elem, fields.len() as u64);
                let values = fields.into_iter().map(|field| self.unsize(field, elem)).collect();
                let tmp = self
                    .temp(array, Rvalue::Aggregate(Box::new(AggregateKind::Array(elem)), values));
                let src = self.shared(tmp);
                let values = self.unsize(src, target);
                self.spanned([formatter, name, values])
            } else {
                let span = self.span;
                [formatter, name]
                    .into_iter()
                    .chain(fields.into_iter().map(|field| self.unsize(field, target)))
                    .map(|node| Spanned { node, span })
                    .collect()
            }
        };
        self.call(helper_did, &[r.into()], inputs, Place::return_place(), UnwindAction::Continue);
    }
}
