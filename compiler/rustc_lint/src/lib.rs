//! Lints, aka compiler warnings.
//!
//! A 'lint' check is a kind of miscellaneous constraint that a user _might_
//! want to enforce, but might reasonably want to permit as well, on a
//! module-by-module basis. They contrast with static constraints enforced by
//! other phases of the compiler, which are generally required to hold in order
//! to compile the program at all.
//!
//! Most lints can be written as [`LintPass`] instances. These run after
//! all other analyses. The `LintPass`es built into rustc are defined
//! within [rustc_lint_defs::builtin],
//! which has further comments on how to add such a lint.
//! rustc can also load external lint plugins, as is done for Clippy.
//!
//! See <https://rustc-dev-guide.rust-lang.org/diagnostics.html> for an
//! overview of how lints are implemented.
//!
//! ## Note
//!
//! This API is completely unstable and subject to change.

// tidy-alphabetical-start
#![cfg_attr(bootstrap, feature(titlecase))]
#![feature(default_field_values)]
#![feature(deref_patterns)]
#![feature(iter_order_by)]
#![feature(option_into_flat_iter)]
#![feature(register_tool)]
#![feature(try_blocks)]
#![register_tool(lint)]
// tidy-alphabetical-end

mod async_closures;
mod async_fn_in_trait;
mod autorefs;
pub mod builtin;
mod c_void_returns;
mod context;
mod dangling;
mod default_could_be_derived;
mod deref_into_dyn_supertrait;
mod diagnostics;
mod disallowed_pass_by_ref;
mod drop_forget_useless;
mod early;
mod enum_intrinsics_non_enums;
mod expect;
mod for_loops_over_fallibles;
mod foreign_modules;
mod function_cast_as_integer;
mod gpukernel_abi;
mod if_let_rescope;
mod impl_trait_overcaptures;
mod implicit_provenance_casts;
mod interior_mutable_consts;
mod internal;
mod invalid_from_utf8;
mod late;
mod let_underscore;
mod levels;
pub mod lifetime_syntax;
mod macro_expr_fragment_specifier_2024_migration;
mod map_unit_fn;
mod multiple_supertrait_upcastable;
mod non_ascii_idents;
mod non_fmt_panic;
mod non_local_def;
mod nonstandard_style;
mod noop_method_call;
mod opaque_hidden_inferred_bound;
mod passes;
mod precedence;
mod ptr_nulls;
mod raw_borrows_via_references;
mod redundant_semicolon;
mod reference_casting;
mod runtime_symbols;
mod shadowed_into_iter;
mod static_mut_refs;
mod traits;
mod transmute;
mod types;
mod unit_bindings;
mod unmarked_unchecked_type_aliases;
mod unqualified_local_imports;
pub mod unused;
mod utils;

use async_closures::AsyncClosureUsage;
use async_fn_in_trait::AsyncFnInTrait;
use autorefs::*;
use builtin::*;
use c_void_returns::*;
use dangling::*;
use default_could_be_derived::DefaultCouldBeDerived;
use deref_into_dyn_supertrait::*;
use disallowed_pass_by_ref::*;
use drop_forget_useless::*;
use enum_intrinsics_non_enums::EnumIntrinsicsNonEnums;
use for_loops_over_fallibles::*;
use function_cast_as_integer::*;
use gpukernel_abi::*;
use if_let_rescope::IfLetRescope;
use impl_trait_overcaptures::ImplTraitOvercaptures;
use implicit_provenance_casts::ImplicitProvenanceCasts;
use interior_mutable_consts::*;
use internal::*;
use invalid_from_utf8::*;
use let_underscore::*;
use lifetime_syntax::*;
use macro_expr_fragment_specifier_2024_migration::*;
use map_unit_fn::*;
use multiple_supertrait_upcastable::*;
use non_ascii_idents::*;
use non_fmt_panic::NonPanicFmt;
use non_local_def::*;
use nonstandard_style::*;
use noop_method_call::*;
use opaque_hidden_inferred_bound::*;
use precedence::*;
use ptr_nulls::*;
use raw_borrows_via_references::*;
use redundant_semicolon::*;
use reference_casting::*;
use runtime_symbols::*;
use rustc_data_structures::unord::UnordSet;
use rustc_hir::def_id::LocalModId;
use rustc_middle::query::Providers;
use rustc_middle::ty::TyCtxt;
use shadowed_into_iter::ShadowedIntoIter;
pub use shadowed_into_iter::{ARRAY_INTO_ITER, BOXED_SLICE_INTO_ITER};
use static_mut_refs::*;
use traits::*;
use transmute::CheckTransmutes;
use types::*;
use unit_bindings::*;
use unmarked_unchecked_type_aliases::UnmarkedUncheckedTypeAliases;
use unqualified_local_imports::*;
use unused::must_use::*;
use unused::*;

#[rustfmt::skip]
pub use builtin::MissingDoc;
pub use context::{EarlyContext, LateContext, LintContext, LintStore};
pub use early::diagnostics::DiagAndSess;
pub use early::{EarlyCheckNode, check_ast_node};
pub use late::{check_crate, late_lint_mod, unerased_lint_store};
pub use levels::LintLevelsBuilder;
pub use passes::{EarlyLintPass, LateLintPass};
pub use rustc_errors::BufferedEarlyLint;
pub use rustc_lint_defs::Level::{self, *};
pub use rustc_lint_defs::{
    Applicability, FutureIncompatibleInfo, Lint, LintId, LintPass, LintVec, declare_lint,
    declare_lint_pass, declare_tool_lint, impl_lint_pass,
};
pub use utils::std_or_core;

pub fn provide(providers: &mut Providers) {
    levels::provide(providers);
    expect::provide(providers);
    foreign_modules::provide(providers);
    *providers = Providers { lint_mod, ..*providers };
}

fn lint_mod(tcx: TyCtxt<'_>, mod_id: LocalModId) {
    late_lint_mod(tcx, mod_id, BuiltinCombinedLateLintModPass::new());
}

early_lint_methods!(
    declare_combined_early_lint_pass,
    [
        pub BuiltinCombinedPreExpansionLintPass,
        [
            // tidy-alphabetical-start
            KeywordIdents: KeywordIdents,
            // tidy-alphabetical-end
        ]
    ]
);

early_lint_methods!(
    declare_combined_early_lint_pass,
    [
        pub BuiltinCombinedEarlyLintPass,
        [
            // tidy-alphabetical-start
            AnonymousParameters: AnonymousParameters,
            DoubleNegations: DoubleNegations,
            DuplicateParameterNames: DuplicateParameterNames,
            EllipsisInclusiveRangePatterns: EllipsisInclusiveRangePatterns::default(),
            Expr2024: Expr2024,
            IncompleteInternalFeatures: IncompleteInternalFeatures,
            NonAsciiIdents: NonAsciiIdents,
            NonCamelCaseTypes: NonCamelCaseTypes,
            Precedence: Precedence,
            RedundantSemicolons: RedundantSemicolons,
            SpecialModuleName: SpecialModuleName,
            UnsafeCode: UnsafeCode,
            UnusedBraces: UnusedBraces,
            UnusedImportBraces: UnusedImportBraces,
            UnusedParens: UnusedParens::default(),
            WhileTrue: WhileTrue,
            // tidy-alphabetical-end
        ]
    ]
);

early_lint_methods!(
    declare_combined_early_lint_pass,
    [
        InternalCombinedEarlyLintPass,
        [
            // tidy-alphabetical-start
            BadUseOfFindAttr: BadUseOfFindAttr,
            ImplicitSysrootCrateImport: ImplicitSysrootCrateImport,
            LintPassImpl: LintPassImpl,
            // tidy-alphabetical-end
        ]
    ]
);

late_lint_methods!(
    declare_combined_late_lint_pass,
    [
        BuiltinCombinedLateLintModPass,
        [
            // tidy-alphabetical-start
            AsmLabels: AsmLabels,
            AsyncClosureUsage: AsyncClosureUsage,
            AsyncFnInTrait: AsyncFnInTrait,
            CVoidReturns: CVoidReturns,
            CheckTransmutes: CheckTransmutes,
            DanglingPointers: DanglingPointers,
            DefaultCouldBeDerived: DefaultCouldBeDerived,
            DerefIntoDynSupertrait: DerefIntoDynSupertrait,
            DerefNullPtr: DerefNullPtr,
            DropForgetUseless: DropForgetUseless,
            DropTraitConstraints: DropTraitConstraints,
            EnumIntrinsicsNonEnums: EnumIntrinsicsNonEnums,
            ExplicitOutlivesRequirements: ExplicitOutlivesRequirements,
            ForLoopsOverFallibles: ForLoopsOverFallibles,
            FunctionCastsAsInteger: FunctionCastsAsInteger,
            IfLetRescope: IfLetRescope::default(),
            ImplTraitOvercaptures: ImplTraitOvercaptures,
            ImplicitAutorefs: ImplicitAutorefs,
            ImplicitProvenanceCasts: ImplicitProvenanceCasts,
            ImproperCTypesLint: ImproperCTypesLint::default(),
            ImproperGpuKernelLint: ImproperGpuKernelLint,
            InteriorMutableConsts: InteriorMutableConsts,
            InternalEqTraitMethodImpls: InternalEqTraitMethodImpls,
            InvalidAtomicOrdering: InvalidAtomicOrdering,
            InvalidFromUtf8: InvalidFromUtf8,
            InvalidNoMangleItems: InvalidNoMangleItems,
            InvalidReferenceCasting: InvalidReferenceCasting,
            InvalidValue: InvalidValue,
            LetUnderscore: LetUnderscore,
            LifetimeSyntax: LifetimeSyntax,
            MapUnitFn: MapUnitFn,
            // Depends on types used in type definitions
            MissingCopyImplementations: MissingCopyImplementations,
            MissingDebugImplementations: MissingDebugImplementations,
            MissingDoc: MissingDoc,
            MultipleSupertraitUpcastable: MultipleSupertraitUpcastable,
            MutableTransmutes: MutableTransmutes,
            NonLocalDefinitions: NonLocalDefinitions::default(),
            NonPanicFmt: NonPanicFmt,
            NonShorthandFieldPatterns: NonShorthandFieldPatterns,
            NonSnakeCase: NonSnakeCase,
            NonUpperCaseGlobals: NonUpperCaseGlobals,
            NoopMethodCall: NoopMethodCall,
            OpaqueHiddenInferredBound: OpaqueHiddenInferredBound,
            PathStatements: PathStatements,
            // Depends on referenced function signatures in expressions
            PtrNullChecks: PtrNullChecks,
            RawBorrowsViaReferences: RawBorrowsViaReferences,
            RuntimeSymbols: RuntimeSymbols,
            ShadowedIntoIter: ShadowedIntoIter,
            StaticMutRefs: StaticMutRefs,
            TrivialConstraints: TrivialConstraints,
            TypeAliasBounds: TypeAliasBounds,
            TypeLimits: TypeLimits::new(),
            UngatedAsyncFnTrackCaller: UngatedAsyncFnTrackCaller,
            UnitBindings: UnitBindings,
            UnmarkedUncheckedTypeAliases: UnmarkedUncheckedTypeAliases,
            UnqualifiedLocalImports: UnqualifiedLocalImports,
            // Depends on effective visibilities
            UnreachablePub: UnreachablePub,
            UnstableFeatures: UnstableFeatures,
            UnusedAllocation: UnusedAllocation,
            // Depends on referenced function signatures in expressions
            UnusedResults: UnusedResults,
            VariantSizeDifferences: VariantSizeDifferences,
            // tidy-alphabetical-end
        ]
    ]
);

late_lint_methods!(
    declare_combined_late_lint_pass,
    [
        InternalCombinedLateLintModPass,
        [
            // tidy-alphabetical-start
            BadOptAccess: BadOptAccess,
            DefaultHashTypes: DefaultHashTypes,
            DisallowedPassByRef: DisallowedPassByRef,
            LintMustMatchExhaustively: LintMustMatchExhaustively,
            MissingGenericTypeVisitableDerive: MissingGenericTypeVisitableDerive,
            QueryStability: QueryStability,
            SymbolInternStringLiteral: SymbolInternStringLiteral,
            TyTyKind: TyTyKind,
            TypeIr: TypeIr,
            // tidy-alphabetical-end
        ]
    ]
);

pub fn new_lint_store(internal_lints: bool) -> LintStore {
    let mut lint_store = LintStore::new();

    register_builtins(&mut lint_store);
    if internal_lints {
        register_internals(&mut lint_store);
    }

    lint_store
}

/// Tell the `LintStore` about all the built-in lints (the ones
/// defined in this crate and the ones defined in
/// `rustc_lint_defs::builtin`).
fn register_builtins(store: &mut LintStore) {
    macro_rules! add_lint_group {
        ($name:expr, $($lint:ident),*) => (
            store.register_group(false, $name, None, vec![$(LintId::of($lint)),*]);
        )
    }

    store.register_lints(&BuiltinCombinedPreExpansionLintPass::lint_vec());
    store.register_lints(&BuiltinCombinedEarlyLintPass::lint_vec());
    store.register_lints(&BuiltinCombinedLateLintModPass::lint_vec());
    store.register_lints(&foreign_modules::lint_vec());
    store.register_lints(&hardwired::lint_vec());

    add_lint_group!(
        "nonstandard_style",
        NON_CAMEL_CASE_TYPES,
        NON_SNAKE_CASE,
        NON_UPPER_CASE_GLOBALS
    );

    add_lint_group!(
        "unused",
        UNUSED_IMPORTS,
        UNUSED_VARIABLES,
        UNUSED_VISIBILITIES,
        UNUSED_ASSIGNMENTS,
        DEAD_CODE,
        UNUSED_MUT,
        UNREACHABLE_CFG_SELECT_PREDICATES,
        UNREACHABLE_CODE,
        UNREACHABLE_PATTERNS,
        UNUSED_MUST_USE,
        UNUSED_UNSAFE,
        PATH_STATEMENTS,
        UNUSED_ATTRIBUTES,
        UNUSED_MACROS,
        UNUSED_MACRO_RULES,
        UNUSED_ALLOCATION,
        UNUSED_DOC_COMMENTS,
        UNUSED_EXTERN_CRATES,
        UNUSED_FEATURES,
        UNUSED_LABELS,
        UNUSED_PARENS,
        UNUSED_BRACES,
        REDUNDANT_SEMICOLONS,
        MAP_UNIT_FN,
        REPEATED_REPRS
    );

    add_lint_group!("let_underscore", LET_UNDERSCORE_DROP, LET_UNDERSCORE_LOCK);

    add_lint_group!(
        "rust_2018_idioms",
        BARE_TRAIT_OBJECTS,
        UNUSED_EXTERN_CRATES,
        ELLIPSIS_INCLUSIVE_RANGE_PATTERNS,
        ELIDED_LIFETIMES_IN_PATHS,
        EXPLICIT_OUTLIVES_REQUIREMENTS // FIXME(#52665, #47816) not always applicable and not all
                                       // macros are ready for this yet.
                                       // UNREACHABLE_PUB,

                                       // FIXME macro crates are not up for this yet, too much
                                       // breakage is seen if we try to encourage this lint.
                                       // MACRO_USE_EXTERN_CRATE
    );

    add_lint_group!("keyword_idents", KEYWORD_IDENTS_2018, KEYWORD_IDENTS_2024);

    add_lint_group!(
        "refining_impl_trait",
        REFINING_IMPL_TRAIT_REACHABLE,
        REFINING_IMPL_TRAIT_INTERNAL
    );

    add_lint_group!("deprecated_safe", DEPRECATED_SAFE_2024);

    add_lint_group!(
        "unknown_or_malformed_diagnostic_attributes",
        MALFORMED_DIAGNOSTIC_ATTRIBUTES,
        MALFORMED_DIAGNOSTIC_FORMAT_LITERALS,
        MISPLACED_DIAGNOSTIC_ATTRIBUTES,
        UNKNOWN_DIAGNOSTIC_ATTRIBUTES
    );

    // Register renamed and removed lints.
    store.register_renamed("single_use_lifetime", "single_use_lifetimes");
    store.register_renamed("elided_lifetime_in_path", "elided_lifetimes_in_paths");
    store.register_renamed("bare_trait_object", "bare_trait_objects");
    store.register_renamed("unstable_name_collision", "unstable_name_collisions");
    store.register_renamed("unused_doc_comment", "unused_doc_comments");
    store.register_renamed("async_idents", "keyword_idents_2018");
    store.register_renamed("exceeding_bitshifts", "arithmetic_overflow");
    store.register_renamed("redundant_semicolon", "redundant_semicolons");
    store.register_renamed("overlapping_patterns", "overlapping_range_endpoints");
    store.register_renamed("disjoint_capture_migration", "rust_2021_incompatible_closure_captures");
    store.register_renamed("or_patterns_back_compat", "rust_2021_incompatible_or_patterns");
    store.register_renamed("non_fmt_panic", "non_fmt_panics");
    store.register_renamed("unused_tuple_struct_fields", "dead_code");
    store.register_renamed("static_mut_ref", "static_mut_refs");
    store.register_renamed("temporary_cstring_as_ptr", "dangling_pointers_from_temporaries");
    store.register_renamed("elided_named_lifetimes", "mismatched_lifetime_syntaxes");
    store.register_renamed("fuzzy_provenance_casts", "implicit_provenance_casts");
    store.register_renamed("lossy_provenance_casts", "implicit_provenance_casts");

    // These were moved to tool lints, but rustc still sees them when compiling normally, before
    // tool lints are registered, so `check_tool_name_for_backwards_compat` doesn't work. Use
    // `register_removed` explicitly.
    const RUSTDOC_LINTS: &[&str] = &[
        "broken_intra_doc_links",
        "private_intra_doc_links",
        "missing_crate_level_docs",
        "missing_doc_code_examples",
        "private_doc_tests",
        "invalid_codeblock_attributes",
        "invalid_html_tags",
        "non_autolinks",
    ];
    for rustdoc_lint in RUSTDOC_LINTS {
        store.register_ignored(rustdoc_lint);
    }
    store.register_removed(
        "intra_doc_link_resolution_failure",
        "use `rustdoc::broken_intra_doc_links` instead",
    );
    store.register_removed("rustdoc", "use `rustdoc::all` instead");

    store.register_removed("unknown_features", "replaced by an error");
    store.register_removed("unsigned_negation", "replaced by negate_unsigned feature gate");
    store.register_removed("negate_unsigned", "cast a signed value instead");
    store.register_removed("raw_pointer_derive", "using derive with raw pointers is ok");
    // Register lint group aliases.
    store.register_group_alias("nonstandard_style", "bad_style");
    // This was renamed to `raw_pointer_derive`, which was then removed,
    // so it is also considered removed.
    store.register_removed("raw_pointer_deriving", "using derive with raw pointers is ok");
    store.register_removed("drop_with_repr_extern", "drop flags have been removed");
    store.register_removed("fat_ptr_transmutes", "was accidentally removed back in 2014");
    store.register_removed("deprecated_attr", "use `deprecated` instead");
    store.register_removed(
        "transmute_from_fn_item_types",
        "always cast functions before transmuting them",
    );
    store.register_removed(
        "hr_lifetime_in_assoc_type",
        "converted into hard error, see issue #33685 \
         <https://github.com/rust-lang/rust/issues/33685> for more information",
    );
    store.register_removed(
        "inaccessible_extern_crate",
        "converted into hard error, see issue #36886 \
         <https://github.com/rust-lang/rust/issues/36886> for more information",
    );
    store.register_removed(
        "super_or_self_in_global_path",
        "converted into hard error, see issue #36888 \
         <https://github.com/rust-lang/rust/issues/36888> for more information",
    );
    store.register_removed(
        "overlapping_inherent_impls",
        "converted into hard error, see issue #36889 \
         <https://github.com/rust-lang/rust/issues/36889> for more information",
    );
    store.register_removed(
        "illegal_floating_point_constant_pattern",
        "converted into hard error, see issue #36890 \
         <https://github.com/rust-lang/rust/issues/36890> for more information",
    );
    store.register_removed(
        "illegal_struct_or_enum_constant_pattern",
        "converted into hard error, see issue #36891 \
         <https://github.com/rust-lang/rust/issues/36891> for more information",
    );
    store.register_removed(
        "lifetime_underscore",
        "converted into hard error, see issue #36892 \
         <https://github.com/rust-lang/rust/issues/36892> for more information",
    );
    store.register_removed(
        "extra_requirement_in_impl",
        "converted into hard error, see issue #37166 \
         <https://github.com/rust-lang/rust/issues/37166> for more information",
    );
    store.register_removed(
        "legacy_imports",
        "converted into hard error, see issue #38260 \
         <https://github.com/rust-lang/rust/issues/38260> for more information",
    );
    store.register_removed(
        "coerce_never",
        "converted into hard error, see issue #48950 \
         <https://github.com/rust-lang/rust/issues/48950> for more information",
    );
    store.register_removed(
        "resolve_trait_on_defaulted_unit",
        "converted into hard error, see issue #48950 \
         <https://github.com/rust-lang/rust/issues/48950> for more information",
    );
    store.register_removed(
        "private_no_mangle_fns",
        "no longer a warning, `#[no_mangle]` functions always exported",
    );
    store.register_removed(
        "private_no_mangle_statics",
        "no longer a warning, `#[no_mangle]` statics always exported",
    );
    store.register_removed("bad_repr", "replaced with a generic attribute input check");
    store.register_removed(
        "duplicate_matcher_binding_name",
        "converted into hard error, see issue #57742 \
         <https://github.com/rust-lang/rust/issues/57742> for more information",
    );
    store.register_removed(
        "incoherent_fundamental_impls",
        "converted into hard error, see issue #46205 \
         <https://github.com/rust-lang/rust/issues/46205> for more information",
    );
    store.register_removed(
        "legacy_constructor_visibility",
        "converted into hard error, see issue #39207 \
         <https://github.com/rust-lang/rust/issues/39207> for more information",
    );
    store.register_removed(
        "legacy_directory_ownership",
        "converted into hard error, see issue #37872 \
         <https://github.com/rust-lang/rust/issues/37872> for more information",
    );
    store.register_removed(
        "safe_extern_statics",
        "converted into hard error, see issue #36247 \
         <https://github.com/rust-lang/rust/issues/36247> for more information",
    );
    store.register_removed(
        "parenthesized_params_in_types_and_modules",
        "converted into hard error, see issue #42238 \
         <https://github.com/rust-lang/rust/issues/42238> for more information",
    );
    store.register_removed(
        "duplicate_macro_exports",
        "converted into hard error, see issue #35896 \
         <https://github.com/rust-lang/rust/issues/35896> for more information",
    );
    store.register_removed(
        "nested_impl_trait",
        "converted into hard error, see issue #59014 \
         <https://github.com/rust-lang/rust/issues/59014> for more information",
    );
    store.register_removed("plugin_as_library", "plugins have been deprecated and retired");
    store.register_removed(
        "unsupported_naked_functions",
        "converted into hard error, see RFC 2972 \
         <https://rust-lang.github.io/rfcs/2972-constrained-naked.html> for more information",
    );
    store.register_removed(
        "mutable_borrow_reservation_conflict",
        "now allowed, see issue #59159 \
         <https://github.com/rust-lang/rust/issues/59159> for more information",
    );
    store.register_removed(
        "const_err",
        "converted into hard error, see issue #71800 \
         <https://github.com/rust-lang/rust/issues/71800> for more information",
    );
    store.register_removed(
        "safe_packed_borrows",
        "converted into hard error, see issue #82523 \
         <https://github.com/rust-lang/rust/issues/82523> for more information",
    );
    store.register_removed(
        "unaligned_references",
        "converted into hard error, see issue #82523 \
         <https://github.com/rust-lang/rust/issues/82523> for more information",
    );
    store.register_removed(
        "private_in_public",
        "replaced with another group of lints, see RFC \
         <https://rust-lang.github.io/rfcs/2145-type-privacy.html> for more information",
    );
    store.register_removed(
        "invalid_alignment",
        "converted into hard error, see PR #104616 \
         <https://github.com/rust-lang/rust/pull/104616> for more information",
    );
    store.register_removed(
        "implied_bounds_entailment",
        "converted into hard error, see PR #117984 \
        <https://github.com/rust-lang/rust/pull/117984> for more information",
    );
    store.register_removed(
        "coinductive_overlap_in_coherence",
        "converted into hard error, see PR #118649 \
         <https://github.com/rust-lang/rust/pull/118649> for more information",
    );
    store.register_removed(
        "illegal_floating_point_literal_pattern",
        "no longer a warning, float patterns behave the same as `==`",
    );
    store.register_removed(
        "nontrivial_structural_match",
        "no longer needed, see RFC #3535 \
         <https://rust-lang.github.io/rfcs/3535-constants-in-patterns.html> for more information",
    );
    store.register_removed(
        "suspicious_auto_trait_impls",
        "no longer needed, see issue #93367 \
         <https://github.com/rust-lang/rust/issues/93367> for more information",
    );
    store.register_removed(
        "const_patterns_without_partial_eq",
        "converted into hard error, see RFC #3535 \
         <https://rust-lang.github.io/rfcs/3535-constants-in-patterns.html> for more information",
    );
    store.register_removed(
        "indirect_structural_match",
        "converted into hard error, see RFC #3535 \
         <https://rust-lang.github.io/rfcs/3535-constants-in-patterns.html> for more information",
    );
    store.register_removed(
        "deprecated_cfg_attr_crate_type_name",
        "converted into hard error, see issue #91632 \
         <https://github.com/rust-lang/rust/issues/91632> for more information",
    );
    store.register_removed(
        "pointer_structural_match",
        "converted into hard error, see RFC #3535 \
         <https://rust-lang.github.io/rfcs/3535-constants-in-patterns.html> for more information",
    );
    store.register_removed(
        "box_pointers",
        "it does not detect other kinds of allocations, and existed only for historical reasons",
    );
    store.register_removed(
        "byte_slice_in_packed_struct_with_derive",
        "converted into hard error, see issue #107457 \
         <https://github.com/rust-lang/rust/issues/107457> for more information",
    );
    store.register_removed("writes_through_immutable_pointer", "converted into hard error");
    store.register_removed(
        "const_eval_mutable_ptr_in_final_value",
        "partially allowed now, otherwise turned into a hard error",
    );
    store.register_removed(
        "where_clauses_object_safety",
        "converted into hard error, see PR #125380 \
         <https://github.com/rust-lang/rust/pull/125380> for more information",
    );
    store.register_removed(
        "cenum_impl_drop_cast",
        "converted into hard error, \
         see <https://github.com/rust-lang/rust/issues/73333> for more information",
    );
    store.register_removed(
        "ptr_cast_add_auto_to_object",
        "converted into hard error, see issue #127323 \
         <https://github.com/rust-lang/rust/issues/127323> for more information",
    );
    store.register_removed("unsupported_fn_ptr_calling_conventions", "converted into hard error");
    store.register_removed(
        "undefined_naked_function_abi",
        "converted into hard error, see PR #139001 \
         <https://github.com/rust-lang/rust/issues/139001> for more information",
    );
    store.register_removed(
        "abi_unsupported_vector_types",
        "converted into hard error, \
         see <https://github.com/rust-lang/rust/issues/116558> for more information",
    );
    store.register_removed(
        "missing_fragment_specifier",
        "converted into hard error, \
         see <https://github.com/rust-lang/rust/issues/40107> for more information",
    );
    store.register_removed("wasm_c_abi", "the wasm C ABI has been fixed");
    store.register_removed("soft_unstable", "the general soft-unstable mechanism has been removed");
    store.register_removed(
        "inline_always_mismatching_target_features",
        "replaced by a hard error for `#[inline(always)]` with `#[target_feature]`. \
        This was prior to LLVM23 where combining these could be unsound. See \
        <https://github.com/rust-lang/rust/issues/145574> for more information",
    );
    store.register_removed(
        "repr_transparent_external_private_fields",
        "converted into hard error, \
         see <https://github.com/rust-lang/rust/issues/78586> for more information",
    );
    store.register_removed(
        "repr_transparent_non_zst_fields",
        "converted into hard error, \
         see <https://github.com/rust-lang/rust/issues/78586> for more information",
    );
    store.register_removed(
        "no_mangle_generic_items",
        "converted into hard error, \
         generic items must always be mangled",
    );
    store.register_removed(
        "dependency_on_unit_never_type_fallback",
        "the code warned by this lint no longer compiles",
    );
    store.register_removed(
        "conflicting_repr_hints",
        "converted into a hard error, \
         see <https://github.com/rust-lang/rust/issues/68585> for more information",
    );
    store.register_removed(
        "forbidden_lint_groups",
        "converted into a hard error, \
         see <https://github.com/rust-lang/rust/issues/81670> for more information",
    );
}

fn register_internals(store: &mut LintStore) {
    store.register_lints(&InternalCombinedEarlyLintPass::lint_vec());
    store.register_early_lint_pass(Box::new(|| Box::new(InternalCombinedEarlyLintPass::new())));

    store.register_lints(&InternalCombinedLateLintModPass::lint_vec());
    store.register_late_lint_mod_pass(Box::new(|_| {
        Box::new(InternalCombinedLateLintModPass::new())
    }));

    store.register_group(
        false,
        "rustc::internal",
        None,
        vec![
            // Early pass: LintPassImpl
            LintId::of(LINT_PASS_IMPL_WITHOUT_MACRO),
            // Early pass: ImplicitSysrootCrateImport
            LintId::of(IMPLICIT_SYSROOT_CRATE_IMPORT),
            // Early pass: BadUseOfFindAttr
            LintId::of(BAD_USE_OF_FIND_ATTR),
            // Late pass: DefaultHashTypes
            LintId::of(DEFAULT_HASH_TYPES),
            // Late pass: QueryStability
            LintId::of(POTENTIAL_QUERY_INSTABILITY),
            LintId::of(UNTRACKED_QUERY_INFORMATION),
            // Late pass: TyTyKind
            LintId::of(USAGE_OF_TY_TYKIND),
            LintId::of(USAGE_OF_QUALIFIED_TY),
            // Late pass: TypeIr
            LintId::of(DIRECT_USE_OF_RUSTC_TYPE_IR),
            LintId::of(NON_GLOB_IMPORT_OF_TYPE_IR_INHERENT),
            LintId::of(USAGE_OF_TYPE_IR_INHERENT),
            LintId::of(USAGE_OF_TYPE_IR_TRAITS),
            // Late pass: BadOptAccess
            LintId::of(BAD_OPT_ACCESS),
            // Late pass: DisallowedPassByRef
            LintId::of(DISALLOWED_PASS_BY_REF),
            // Late pass: SymbolInternStringLiteral
            // Note: this one is not included in rustc::internal because rustc_driver crates
            // outside the compiler can't/shouldn't add preinterned symbols. For rustc itself,
            // bootstrap enables this lint manually. For rustdoc,
            // `warn(symbol_intern_string_literal)` is used.
            // LintId::of(SYMBOL_INTERN_STRING_LITERAL),
            //
            // Late pass: LintMustMatchExhaustively
            LintId::of(MUST_MATCH_EXHAUSTIVELY),
            // Late pass: MissingGenericTypeVisitableDerive
            // Note: this one is not included so that it doesn't become effectively warn-by-default
            // (since `rustc::internal` is warn-by-default). Instead, it's enabled manually in
            // each relevant crate.
            // LintId::of(MISSING_GENERIC_TYPE_VISITABLE_DERIVE),
        ],
    );
}

/// Is a pass (which contains `lints`) required to run? Maybe not, e.g. for dependencies built with
/// `--cap-lints=allow`.
///
/// Note: this is a conservative estimate intended for optimization purposes. It might return
/// `true` for a pass that need not run, but it will never return `false` for a pass that must run.
pub fn is_lint_pass_required(skippable: &UnordSet<LintId>, lints: &LintVec) -> bool {
    // A pass without any lints? Clippy sometimes does this, to collect things while traversing.
    // Such a pass must always run.
    if lints.is_empty() {
        return true;
    }

    // Otherwise, the pass must run unless all lints within are skippable.
    !lints.iter().all(|lint| skippable.contains(&LintId::of(lint)))
}

#[cfg(test)]
mod tests;
