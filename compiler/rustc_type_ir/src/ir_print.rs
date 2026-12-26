use std::fmt;

use crate::predicates::{Clause, Predicate};
#[cfg(feature = "nightly")]
use crate::{AliasConst, ClosureKind};
use crate::{
    AliasTerm, AliasTy, Binder, CoercePredicate, Const, ExistentialProjection, ExistentialTraitRef,
    FnSig, HostEffectClause, Interner, OutlivesClause, PatternKind, Placeholder, ProjectionClause,
    Region, SelectAssocCandidate, SubtypePredicate, TraitClause, TraitRef,
};

pub trait IrPrint<T> {
    fn print(t: &T, fmt: &mut fmt::Formatter<'_>) -> fmt::Result;
    fn print_debug(t: &T, fmt: &mut fmt::Formatter<'_>) -> fmt::Result;
}

macro_rules! define_display_via_print {
    ($($ty:ident),+ $(,)?) => {
        $(
            impl<I: Interner> fmt::Display for $ty<I> {
                fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
                    <I as IrPrint<$ty<I>>>::print(self, fmt)
                }
            }
        )*
    }
}

macro_rules! define_debug_via_print {
    ($($ty:ident),+ $(,)?) => {
        $(
            impl<I: Interner> fmt::Debug for $ty<I> {
                fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
                    <I as IrPrint<$ty<I>>>::print_debug(self, fmt)
                }
            }
        )*
    }
}

define_display_via_print!(
    TraitRef,
    TraitClause,
    ExistentialTraitRef,
    ExistentialProjection,
    ProjectionClause,
    SelectAssocCandidate,
    SubtypePredicate,
    CoercePredicate,
    HostEffectClause,
    AliasTy,
    AliasTerm,
    FnSig,
    PatternKind,
);

define_debug_via_print!(TraitRef, ExistentialTraitRef, PatternKind);

impl<I: Interner> fmt::Display for Region<I>
where
    I: IrPrint<Region<I>>,
{
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        <I as IrPrint<Region<I>>>::print(self, fmt)
    }
}

impl<I: Interner + IrPrint<Predicate<I>>> fmt::Display for Predicate<I> {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        <I as IrPrint<Self>>::print(self, fmt)
    }
}

impl<I: Interner + IrPrint<Clause<I>>> fmt::Display for Clause<I> {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        <I as IrPrint<Self>>::print(self, fmt)
    }
}

impl<I: Interner> fmt::Display for Const<I>
where
    I: IrPrint<Const<I>>,
{
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        <I as IrPrint<Const<I>>>::print(self, fmt)
    }
}

impl<I: Interner, T> fmt::Display for OutlivesClause<I, T>
where
    I: IrPrint<OutlivesClause<I, T>>,
{
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        <I as IrPrint<OutlivesClause<I, T>>>::print(self, fmt)
    }
}

impl<I: Interner, T> fmt::Display for Binder<I, T>
where
    I: IrPrint<Binder<I, T>>,
{
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        <I as IrPrint<Binder<I, T>>>::print(self, fmt)
    }
}

impl<I: Interner, T> fmt::Display for Placeholder<I, T>
where
    I: IrPrint<Placeholder<I, T>>,
{
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        <I as IrPrint<Placeholder<I, T>>>::print(self, fmt)
    }
}

/// Formats predicates and clauses for diagnostics, including long-type paths.
///
/// This is a separate trait implemented downstream as `rustc_middle` has some
/// custom diagnostics printing behavior which differs from their `Display`
/// implementation.
#[cfg(feature = "nightly")]
pub trait PredicateDiagFormatter: Interner {
    fn predicate_diag_string(
        predicate: Predicate<Self>,
        path: &mut rustc_error_messages::LongTypes,
    ) -> String;

    fn clause_diag_string(
        clause: Clause<Self>,
        path: &mut rustc_error_messages::LongTypes,
    ) -> String;
}

#[cfg(feature = "nightly")]
mod into_diag_arg_impls {
    use rustc_error_messages::{DiagArgValue, IntoDiagArg};

    use super::*;

    impl<I: PredicateDiagFormatter + IrPrint<Predicate<I>>> IntoDiagArg for Predicate<I> {
        fn into_diag_arg(self, path: &mut rustc_error_messages::LongTypes) -> DiagArgValue {
            I::predicate_diag_string(self, path).full_string()
        }

        fn full_string(self) -> DiagArgValue {
            self.to_string().full_string()
        }
    }

    impl<I: PredicateDiagFormatter + IrPrint<Clause<I>>> IntoDiagArg for Clause<I> {
        fn into_diag_arg(self, path: &mut rustc_error_messages::LongTypes) -> DiagArgValue {
            I::clause_diag_string(self, path).full_string()
        }

        fn full_string(self) -> DiagArgValue {
            self.to_string().full_string()
        }
    }

    impl<I: Interner> IntoDiagArg for TraitRef<I> {
        fn full_string(self) -> DiagArgValue {
            self.to_string().full_string()
        }
    }

    impl<I: Interner> IntoDiagArg for ExistentialTraitRef<I> {
        fn full_string(self) -> DiagArgValue {
            self.to_string().full_string()
        }
    }

    impl<I: Interner + IrPrint<Region<I>>> IntoDiagArg for Region<I> {
        fn full_string(self) -> DiagArgValue {
            self.to_string().full_string()
        }
    }

    impl<I: Interner> IntoDiagArg for AliasConst<I> {
        fn full_string(self) -> DiagArgValue {
            format!("{self:?}").full_string()
        }
    }

    impl<I: Interner> IntoDiagArg for FnSig<I> {
        fn full_string(self) -> DiagArgValue {
            format!("{self:?}").full_string()
        }
    }

    impl<I: Interner, T: IntoDiagArg> IntoDiagArg for Binder<I, T> {
        fn full_string(self) -> DiagArgValue {
            self.skip_binder().full_string()
        }
    }

    impl IntoDiagArg for ClosureKind {
        fn full_string(self) -> DiagArgValue {
            DiagArgValue::Str(self.as_str().into())
        }
    }
}
