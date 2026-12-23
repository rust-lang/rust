use run_make_support::rand::rngs::StdRng;
use run_make_support::rand::seq::IndexedRandom;
use run_make_support::rand::{RngExt, SeedableRng};
use run_make_support::rustc_hash::FxHashSet;

use crate::case::{Base, Case, MirEmission, Start};
use crate::edits::{EditKind, Theme, draw_edit};
use crate::features::FeatureId;
use crate::model::{
    CfgNames, CodegenFlag, CodegenUnits, ConvertOutput, Crate, Damage, DeadCodeLint, DebugInfo,
    Derive, DropImpl, Edit, Edition, ExtraCfg, FeatureSite, FeatureState, FieldOrder, Flow,
    HeldState, Impl, ImplOrder, Inlining, IslandTarget, Item, KillPoint, Lto, Model, Module,
    Nesting, OldIdentity, OldUse, OpaqueType, OptLevel, Output, OverflowChecks, PanicStrategy,
    Placement, ScaledInstance, Signature, SplitDebugInfo, Tagged, TempFiles, Threads,
    UnstableOptions, Variants, Visibility,
};
use crate::run::{Until, run_case};
use crate::{findings, in_parallel};

pub(crate) fn run_fixed_histories() {
    let mut histories = vec![
        vec![
            Edit::SetSaveTemps(TempFiles::Kept),
            Edit::BreakBackend(Crate::A),
            Edit::RepairBackend(Crate::A),
        ],
        vec![Edit::SetUnstableOptions(UnstableOptions::Enabled), Edit::SetValue(7)],
        vec![
            Edit::SetGenericFactor(5),
            Edit::SetScaledInstance(ScaledInstance::SharedFromA),
            Edit::SetGenericFactor(6),
            Edit::SetFieldOrder(FieldOrder::SecondFirst),
            Edit::SetLimit(8),
            Edit::SetMacroMultiplier(7),
        ],
        vec![
            Edit::SetCodegenUnits(CodegenUnits::Four),
            Edit::SetThreads(Threads::Two),
            Edit::SetValue(5),
            Edit::SetOverflowChecks(OverflowChecks::Disabled),
            Edit::SetDeadCodeLint(DeadCodeLint::Allow),
            Edit::SetPrivateMarker(Crate::C, 1),
        ],
        vec![
            Edit::AddItem(1, Item { visibility: Visibility::Public, module: Module::Root }),
            Edit::UseItem(1, Module::Root),
            Edit::SetVisibility(1, Visibility::Private),
        ],
        vec![
            Edit::AddItem(2, Item { visibility: Visibility::Public, module: Module::Root }),
            Edit::UseItem(2, Module::Root),
            Edit::MoveItem(2, Module::Inner),
        ],
        vec![
            Edit::AddItem(3, Item { visibility: Visibility::Private, module: Module::Root }),
            Edit::SetVisibility(3, Visibility::Public),
        ],
        vec![
            Edit::AddItem(4, Item { visibility: Visibility::Public, module: Module::Root }),
            Edit::UseItem(4, Module::Root),
            Edit::UnuseItem(4),
        ],
        vec![
            Edit::AddItem(5, Item { visibility: Visibility::Private, module: Module::Root }),
            Edit::SetVisibility(5, Visibility::Public),
            Edit::UseItem(5, Module::Root),
            Edit::SetValue(9),
        ],
        vec![Edit::AddMethod(2), Edit::AddMethod(5), Edit::SwapMethods(2, 5)],
        vec![Edit::AddMethod(0), Edit::SetScaledInstance(ScaledInstance::SharedFromA)],
        vec![
            Edit::SetSignature(Signature::Scaled),
            Edit::SetInline(Inlining::Inline),
            Edit::SetValue(4),
        ],
        vec![
            Edit::AddItem(6, Item { visibility: Visibility::Public, module: Module::Root }),
            Edit::RemoveItem(6),
        ],
        vec![
            Edit::SetPadding(2),
            Edit::SetPrivateMarker(Crate::A, 3),
            Edit::SetPrivateMarker(Crate::B, 4),
            Edit::SetPrivateMarker(Crate::C, 5),
            Edit::AddMethod(1),
            Edit::RemoveMethod(1),
        ],
        vec![
            Edit::AddItem(1, Item { visibility: Visibility::Public, module: Module::Root }),
            Edit::UseItem(1, Module::Root),
            Edit::RemoveItem(1),
        ],
        vec![
            Edit::AddItem(1, Item { visibility: Visibility::Public, module: Module::Root }),
            Edit::UseItem(1, Module::Root),
            Edit::SetVisibility(1, Visibility::Private),
            Edit::UnuseItem(1),
        ],
        vec![
            Edit::AddItem(1, Item { visibility: Visibility::Public, module: Module::Inner }),
            Edit::UseItem(1, Module::Inner),
            Edit::RemoveItem(1),
            Edit::UnuseItem(1),
        ],
        vec![
            Edit::AddItem(1, Item { visibility: Visibility::Public, module: Module::Root }),
            Edit::UseItem(1, Module::Root),
            Edit::RemoveItem(1),
            Edit::AddItem(1, Item { visibility: Visibility::Public, module: Module::Inner }),
            Edit::MoveItem(1, Module::Root),
        ],
        vec![
            Edit::BreakBackend(Crate::B),
            Edit::SetPrivateMarker(Crate::B, 2),
            Edit::RepairBackend(Crate::B),
        ],
        vec![Edit::BreakBackend(Crate::C), Edit::SetValue(2), Edit::RepairBackend(Crate::C)],
        vec![
            Edit::SetOptLevel(OptLevel::Three),
            Edit::BreakBackend(Crate::B),
            Edit::SetPrivateMarker(Crate::B, 2),
            Edit::RepairBackend(Crate::B),
        ],
        vec![
            Edit::AddItem(7, Item { visibility: Visibility::Private, module: Module::Inner }),
            Edit::MoveItem(7, Module::Root),
        ],
        vec![
            Edit::Batch(vec![
                Edit::SetValue(6),
                Edit::AddMethod(3),
                Edit::SetPrivateMarker(Crate::B, 7),
            ]),
            Edit::Batch(vec![
                Edit::AddItem(8, Item { visibility: Visibility::Public, module: Module::Root }),
                Edit::UseItem(8, Module::Root),
                Edit::SetPadding(1),
            ]),
        ],
        vec![
            Edit::AddImpl(Impl::Direct(Tagged::Second)),
            Edit::AddImpl(Impl::Direct(Tagged::First)),
            Edit::SetImplOrder(ImplOrder::Reversed),
            Edit::RemoveImpl(Impl::Direct(Tagged::Second)),
        ],
        vec![
            Edit::AddImpl(Impl::Marker(Tagged::First)),
            Edit::AddImpl(Impl::Blanket),
            Edit::AddImpl(Impl::Direct(Tagged::First)),
            Edit::RemoveImpl(Impl::Marker(Tagged::First)),
        ],
        vec![
            Edit::AddImpl(Impl::Derive(Tagged::Third, Derive::Clone)),
            Edit::AddImpl(Impl::Derive(Tagged::Third, Derive::Debug)),
        ],
        vec![
            Edit::SetStamp(8),
            Edit::SetConvertOutput(ConvertOutput::U64),
            Edit::SetOpaqueType(OpaqueType::U32),
            Edit::SetHeldState(HeldState::Large),
            Edit::SetPrivateMarker(Crate::P, 1),
            Edit::SetPrivateMarker(Crate::D, 1),
        ],
        vec![Edit::BreakBackend(Crate::P), Edit::RepairBackend(Crate::P)],
        vec![Edit::BreakBackend(Crate::D), Edit::DamageCache(Crate::B, Damage::DeletedObject)],
        Crate::BUILD_ORDER.map(|krate| Edit::SetHeader(krate, 3)).to_vec(),
        vec![
            Edit::SetSplitHeader(2),
            Edit::SetPlacement(Placement::OwnFile),
            Edit::SetSplitHeader(1),
            Edit::Batch(vec![Edit::SetValue(7), Edit::SetSplitHeader(3)]),
        ],
        vec![
            Edit::SetVariants(Variants::Three),
            Edit::SetCapacity(7),
            Edit::SetDefaultMethod(6),
            Edit::SetTable(9),
            Edit::SetDropImpl(DropImpl::Present),
        ],
        vec![
            Edit::SetOptLevel(OptLevel::Two),
            Edit::SetValue(7),
            Edit::SetDebugInfo(DebugInfo::Full),
            Edit::SetValue(8),
        ],
        vec![Edit::SetPanic(PanicStrategy::Abort), Edit::SetValue(7)],
        vec![
            Edit::SetOldUse(OldUse::Present),
            Edit::SetOldValue(31),
            Edit::BreakBackend(Crate::Old),
        ],
        vec![
            Edit::SetDEdition(Edition::E2021),
            Edit::SetDOutput(Output::LibraryAndDylib),
            Edit::SetPrivateMarker(Crate::D, 1),
            Edit::SetEnvironment(4),
        ],
        vec![Edit::SetEnvironment(5)],
        vec![
            Edit::SetFeature(FeatureId::named("env_macro").unwrap(), FeatureState::Version(1)),
            Edit::SetEnvironment(5),
        ],
        vec![
            Edit::SetFeature(
                FeatureId::named("proc_macro_reads_env").unwrap(),
                FeatureState::Version(0),
            ),
            Edit::SetEnvironment(5),
        ],
        vec![
            Edit::SetFlow(Flow::CheckApart),
            Edit::SetValue(5),
            Edit::SetFlow(Flow::Build),
            Edit::SetPrivateMarker(Crate::D, 5),
            Edit::SetFlow(Flow::CheckSharing),
            Edit::Batch(vec![Edit::SetPrivateMarker(Crate::A, 5), Edit::BreakBackend(Crate::D)]),
            Edit::SetFlow(Flow::CheckApart),
        ],
        vec![
            Edit::SetExtraCfg(ExtraCfg::Present),
            Edit::SetCfgNames(CfgNames::Declared),
            Edit::SetExtraCfg(ExtraCfg::Absent),
        ],
        vec![
            Edit::SetLto(Lto::Thin),
            Edit::SetValue(5),
            Edit::BreakBackend(Crate::C),
            Edit::RepairBackend(Crate::C),
            Edit::SetLto(Lto::Fat),
            Edit::SetPrivateMarker(Crate::C, 5),
        ],
        vec![
            Edit::SetOldUse(OldUse::Present),
            Edit::SetOldIdentity(OldIdentity::Older),
            Edit::Batch(vec![Edit::SetOldIdentity(OldIdentity::Old), Edit::SetOldValue(31)]),
            Edit::SetFeatureSite(FeatureSite::OldAndD),
            Edit::SetFeature(
                FeatureId::named("private_field_size").unwrap(),
                FeatureState::Version(0),
            ),
            Edit::SetFeature(
                FeatureId::named("private_field_size").unwrap(),
                FeatureState::Version(1),
            ),
            Edit::SetNesting(Nesting::Nested),
        ],
        vec![
            Edit::SetDOutput(Output::LibraryAndRustDylib),
            Edit::SetValue(5),
            Edit::SetPrivateMarker(Crate::D, 5),
        ],
        vec![
            Edit::SetOptLevel(OptLevel::One),
            Edit::SetOptLevel(OptLevel::Three),
            Edit::SetValue(5),
            Edit::SetOptLevel(OptLevel::Size),
            Edit::SetOptLevel(OptLevel::MinSize),
        ],
        vec![
            Edit::SetDebugInfo(DebugInfo::LineTables),
            Edit::SetDebugInfo(DebugInfo::Limited),
            Edit::SetSplitDebugInfo(SplitDebugInfo::Unpacked),
            Edit::SetPadding(2),
            Edit::SetSplitDebugInfo(SplitDebugInfo::Off),
        ],
        vec![
            Edit::SetCodegenFlag(CodegenFlag::NoDebugAssertions),
            Edit::SetCodegenFlag(CodegenFlag::LegacyMangling),
            Edit::SetCodegenFlag(CodegenFlag::MoreMirOptimizations),
            Edit::SetValue(5),
            Edit::SetCodegenFlag(CodegenFlag::FramePointers),
            Edit::SetCodegenFlag(CodegenFlag::NativeCpu),
        ],
        IslandTarget::available()
            .into_iter()
            .filter(|target| *target != IslandTarget::Host)
            .map(Edit::SetIslandTarget)
            .chain([Edit::SetIslandValue(5)])
            .collect(),
        vec![Edit::SetPreamble(2)],
        vec![
            Edit::SetFlow(Flow::CheckSharing),
            Edit::SetFeature(
                FeatureId::named("inline_const_panic").unwrap(),
                FeatureState::Version(1),
            ),
        ],
    ];
    for damage in Damage::all() {
        histories.push(vec![
            Edit::SetPrivateMarker(Crate::D, 1),
            Edit::DamageCache(Crate::D, damage),
            Edit::Batch(vec![Edit::SetValue(7), Edit::DamageCache(Crate::A, damage)]),
        ]);
    }
    for point in KillPoint::ALL {
        histories.push(vec![
            Edit::InterruptBuild(Crate::B, point),
            Edit::Batch(vec![Edit::SetValue(7), Edit::InterruptBuild(Crate::A, point)]),
            Edit::Batch(vec![
                Edit::SetPrivateMarker(Crate::C, 1),
                Edit::InterruptBuild(Crate::C, point),
            ]),
        ]);
    }
    let covered: FxHashSet<EditKind> = histories.iter().flatten().map(EditKind::of).collect();
    let missing: Vec<EditKind> =
        EditKind::ALL.into_iter().filter(|kind| !covered.contains(kind)).collect();
    assert!(missing.is_empty(), "explicit histories do not cover every edit kind: {missing:?}");
    for krate in Crate::BUILD_ORDER.into_iter().filter(|krate| *krate != Crate::Island) {
        assert!(
            histories.iter().flatten().any(|edit| *edit == Edit::BreakBackend(krate)),
            "explicit histories never break the backend of `{}`",
            krate.name()
        );
    }
    for krate in [Crate::P, Crate::A, Crate::B, Crate::D, Crate::C] {
        assert!(
            histories
                .iter()
                .flatten()
                .flat_map(Edit::parts)
                .any(|edit| matches!(edit, Edit::SetPrivateMarker(marked, _) if *marked == krate)),
            "explicit histories never change the private marker of `{}`",
            krate.name()
        );
    }
    for visibility in Visibility::ALL {
        for module in Module::ALL {
            let item = Item { visibility, module };
            assert!(
                histories
                    .iter()
                    .flatten()
                    .any(|edit| matches!(edit, Edit::AddItem(_, added) if *added == item)),
                "explicit histories never add a {item:?}"
            );
        }
    }
    let mut cases = Vec::new();
    for edits in histories {
        let start = Start { mir: MirEmission::Emitted, base: Base::Bare, setup: Vec::new() };
        cases.push(Case { start, edits });
    }
    for id in FeatureId::all() {
        let versions = 0..id.feature().expected.len();
        let edits: Vec<Edit> =
            versions.map(|version| Edit::SetFeature(id, FeatureState::Version(version))).collect();
        let in_d =
            vec![Edit::SetFeatureSite(FeatureSite::AAndD), Edit::SetNesting(Nesting::Nested)];
        for (mir, setup) in [(MirEmission::Emitted, Vec::new()), (MirEmission::Omitted, in_d)] {
            let start = Start { mir, base: Base::Bare, setup };
            cases.push(Case { start, edits: edits.clone() });
        }
    }
    for case in &cases {
        let text = case.to_string();
        assert_eq!(text.parse::<Case>().unwrap(), *case, "`{text}` reads back as another case");
    }

    in_parallel("the fixed histories", &cases, |case| {
        findings::collect(run_case(None, case, Until::Undone))
    });
}

fn draw_start(rng: &mut StdRng) -> (Start, Model) {
    let mut start = Start {
        mir: *MirEmission::ALL.choose(rng).unwrap(),
        base: Base::Connected,
        setup: Vec::new(),
    };
    let mut model = start.model().expect("a model without setup can be built");
    let features = &[Theme::Features][..];
    let flags = &[Theme::Session][..];
    let sources = &[Theme::Api, Theme::Codegen, Theme::Impls, Theme::Types][..];
    for themes in [features, flags, features, flags, sources, features, flags] {
        let edit = draw_edit(themes, &model, rng);
        let longer = Start { setup: [&start.setup[..], &[edit]].concat(), ..start.clone() };
        if let Ok(longer_model) = longer.model() {
            (start, model) = (longer, longer_model);
        }
    }
    (start, model)
}

impl Case {
    pub(crate) fn generate(seed: u64) -> Case {
        let rng = &mut StdRng::seed_from_u64(seed);
        let (start, mut model) = draw_start(rng);
        let count = rng.random_range(1..=Theme::ALL.len());
        let themes: Vec<Theme> = Theme::ALL.sample(rng, count).copied().collect();
        let mut edits = Vec::new();
        for _ in 0..6 {
            let theme = *themes
                .choose_weighted(rng, |theme| theme.weight())
                .expect("the weights are positive");
            let edit = draw_edit(&[theme], &model, rng);
            let Ok(_) = model.apply(&edit) else { panic!("{edit:?} does not apply") };
            edits.push(edit);
        }
        Case { start, edits }
    }
}
