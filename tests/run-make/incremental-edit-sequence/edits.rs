use run_make_support::rand::RngExt;
use run_make_support::rand::rngs::StdRng;
use run_make_support::rand::seq::IndexedRandom;

use crate::features::FeatureId;
use crate::model::{
    CfgNames, CodegenFlag, CodegenUnits, ConvertOutput, Crate, Damage, DeadCodeLint, DebugInfo,
    DropImpl, Edit, Edition, ExtraCfg, FeatureSite, FeatureState, FieldOrder, Flow, HeldState,
    Impl, ImplOrder, Inapplicable, Inlining, IslandTarget, Item, KillPoint, Lto, Model, Module,
    Nesting, OldIdentity, OldUse, OpaqueType, OptLevel, Output, OverflowChecks, PanicStrategy,
    Placement, ScaledInstance, Signature, SplitDebugInfo, TempFiles, Threads, UnstableOptions,
    Variants, Visibility,
};
use crate::parse::choices;

pub(crate) fn draw_edit(themes: &[Theme], model: &Model, rng: &mut StdRng) -> Edit {
    let mut kinds: Vec<EditKind> =
        EditKind::ALL.into_iter().filter(|kind| themes.contains(&kind.theme())).collect();
    loop {
        let kind = *kinds
            .choose_weighted(rng, |kind| kind.weight())
            .expect("an edit of one of the kinds applies");
        let mut edits = kind.candidates(model, rng);
        edits.retain(|edit| match model.clone().apply(edit) {
            Ok(_) => true,
            Err(Inapplicable) => false,
        });
        match edits.choose(rng) {
            Some(edit) => return edit.clone(),
            None => kinds.retain(|other| *other != kind),
        }
    }
}

choices! {
    Theme {
        Api,
        Dispatch,
        Codegen,
        Impls,
        Types,
        Features,
        Positions,
        Session,
        Recovery,
        Batch,
    }
}

impl Theme {
    pub(crate) fn weight(self) -> usize {
        match self {
            Theme::Api => 17,
            Theme::Dispatch => 7,
            Theme::Codegen => 8,
            Theme::Impls => 8,
            Theme::Types => 7,
            Theme::Features => 20,
            Theme::Positions => 6,
            Theme::Session => 8,
            Theme::Recovery => 7,
            Theme::Batch => 2,
        }
    }
}

macro_rules! edit_kinds {
    ($($kind:ident($theme:ident, $weight:literal)),* $(,)?) => {
        choices! {
            EditKind { $($kind),* }
        }

        impl EditKind {
            pub(crate) fn theme(self) -> Theme {
                match self {
                    $(EditKind::$kind => Theme::$theme),*
                }
            }

            fn weight(self) -> usize {
                match self {
                    $(EditKind::$kind => $weight),*
                }
            }

            pub(crate) fn of(edit: &Edit) -> EditKind {
                match edit {
                    $(Edit::$kind { .. } => EditKind::$kind),*
                }
            }
        }
    };
}

edit_kinds!(
    SetValue(Api, 1),
    SetSignature(Api, 1),
    SetInline(Codegen, 1),
    SetPadding(Positions, 1),
    SetHeader(Positions, 3),
    SetPreamble(Positions, 1),
    SetPrivateMarker(Positions, 5),
    AddItem(Api, 4),
    RemoveItem(Api, 2),
    SetVisibility(Api, 2),
    MoveItem(Api, 2),
    UseItem(Api, 3),
    UnuseItem(Api, 2),
    AddMethod(Dispatch, 3),
    RemoveMethod(Dispatch, 2),
    SwapMethods(Dispatch, 2),
    SetSaveTemps(Session, 1),
    SetUnstableOptions(Session, 1),
    SetCodegenUnits(Session, 1),
    SetThreads(Session, 1),
    SetOverflowChecks(Session, 1),
    SetDeadCodeLint(Session, 1),
    SetGenericFactor(Codegen, 1),
    SetScaledInstance(Codegen, 2),
    SetFieldOrder(Codegen, 2),
    SetLimit(Codegen, 1),
    SetMacroMultiplier(Codegen, 1),
    AddImpl(Impls, 4),
    RemoveImpl(Impls, 3),
    SetImplOrder(Impls, 1),
    SetStamp(Types, 1),
    SetConvertOutput(Types, 2),
    SetOpaqueType(Types, 2),
    SetHeldState(Types, 2),
    SetPlacement(Positions, 2),
    SetSplitHeader(Positions, 2),
    SetVariants(Types, 2),
    SetCapacity(Types, 2),
    SetDefaultMethod(Types, 1),
    SetTable(Types, 1),
    SetDropImpl(Types, 2),
    SetFeature(Features, 6),
    SetOldValue(Features, 1),
    SetOldUse(Features, 1),
    SetOptLevel(Session, 1),
    SetDebugInfo(Session, 1),
    SetPanic(Session, 1),
    SetDEdition(Session, 1),
    SetDOutput(Session, 1),
    SetEnvironment(Session, 1),
    SetSplitDebugInfo(Session, 1),
    SetCodegenFlag(Session, 2),
    SetLto(Session, 1),
    SetFlow(Session, 4),
    SetExtraCfg(Session, 1),
    SetCfgNames(Session, 1),
    SetFeatureSite(Features, 1),
    SetNesting(Features, 1),
    SetOldIdentity(Features, 1),
    SetIslandValue(Positions, 1),
    SetIslandTarget(Session, 1),
    DamageCache(Recovery, 3),
    InterruptBuild(Recovery, 3),
    BreakBackend(Recovery, 2),
    RepairBackend(Recovery, 2),
    Batch(Batch, 2),
);

impl EditKind {
    fn candidates(self, model: &Model, rng: &mut StdRng) -> Vec<Edit> {
        let items = |rng: &mut StdRng| -> Vec<u32> {
            let items: Vec<u32> = model.items.keys().copied().collect();
            let used: Vec<u32> =
                items.iter().copied().filter(|item| model.b_uses.contains_key(item)).collect();
            prefer(used, items, rng)
        };
        match self {
            EditKind::SetValue => each(0..10, Edit::SetValue),
            EditKind::SetSignature => each(Signature::ALL, Edit::SetSignature),
            EditKind::SetInline => each(Inlining::ALL, Edit::SetInline),
            EditKind::SetPadding => each(0..4, Edit::SetPadding),
            EditKind::SetHeader => each(crates_and(0..4), |(krate, to)| Edit::SetHeader(krate, to)),
            EditKind::SetPreamble => each(0..4, Edit::SetPreamble),
            EditKind::SetPrivateMarker => {
                each(crates_and(0..10), |(krate, to)| Edit::SetPrivateMarker(krate, to))
            }
            EditKind::AddItem => {
                let visibility = *Visibility::ALL.choose(rng).unwrap();
                let module = *Module::ALL.choose(rng).unwrap();
                each(0..10, |item| Edit::AddItem(item, Item { visibility, module }))
            }
            EditKind::RemoveItem => each(items(rng), Edit::RemoveItem),
            EditKind::SetVisibility => items(rng)
                .into_iter()
                .flat_map(|item| Visibility::ALL.map(|to| Edit::SetVisibility(item, to)))
                .collect(),
            EditKind::MoveItem => items(rng)
                .into_iter()
                .flat_map(|item| Module::ALL.map(|to| Edit::MoveItem(item, to)))
                .collect(),
            EditKind::UseItem => model
                .items
                .iter()
                .filter(|(_, value)| value.visibility == Visibility::Public)
                .map(|(item, value)| Edit::UseItem(*item, value.module))
                .collect(),
            EditKind::UnuseItem => each(model.b_uses.keys().copied(), Edit::UnuseItem),
            EditKind::AddMethod => each(0..10, Edit::AddMethod),
            EditKind::RemoveMethod => each(model.methods.iter().copied(), Edit::RemoveMethod),
            EditKind::SwapMethods => model
                .methods
                .iter()
                .flat_map(|first| each(&model.methods, |second| Edit::SwapMethods(*first, *second)))
                .collect(),
            EditKind::SetSaveTemps => each(TempFiles::ALL, Edit::SetSaveTemps),
            EditKind::SetUnstableOptions => each(UnstableOptions::ALL, Edit::SetUnstableOptions),
            EditKind::SetCodegenUnits => each(CodegenUnits::ALL, Edit::SetCodegenUnits),
            EditKind::SetThreads => each(Threads::ALL, Edit::SetThreads),
            EditKind::SetOverflowChecks => each(OverflowChecks::ALL, Edit::SetOverflowChecks),
            EditKind::SetDeadCodeLint => each(DeadCodeLint::ALL, Edit::SetDeadCodeLint),
            EditKind::SetGenericFactor => each(0..10, Edit::SetGenericFactor),
            EditKind::SetScaledInstance => each(ScaledInstance::ALL, Edit::SetScaledInstance),
            EditKind::SetFieldOrder => each(FieldOrder::ALL, Edit::SetFieldOrder),
            EditKind::SetLimit => each(0..10, Edit::SetLimit),
            EditKind::SetMacroMultiplier => each(0..10, Edit::SetMacroMultiplier),
            EditKind::AddImpl => each(Impl::all(), Edit::AddImpl),
            EditKind::RemoveImpl => each(model.impls.iter().copied(), Edit::RemoveImpl),
            EditKind::SetImplOrder => each(ImplOrder::ALL, Edit::SetImplOrder),
            EditKind::SetStamp => each(0..10, Edit::SetStamp),
            EditKind::SetConvertOutput => each(ConvertOutput::ALL, Edit::SetConvertOutput),
            EditKind::SetOpaqueType => each(OpaqueType::ALL, Edit::SetOpaqueType),
            EditKind::SetHeldState => each(HeldState::ALL, Edit::SetHeldState),
            EditKind::SetPlacement => each(Placement::ALL, Edit::SetPlacement),
            EditKind::SetSplitHeader => each(0..4, Edit::SetSplitHeader),
            EditKind::SetVariants => each(Variants::ALL, Edit::SetVariants),
            EditKind::SetCapacity => each(0..10, Edit::SetCapacity),
            EditKind::SetDefaultMethod => each(0..10, Edit::SetDefaultMethod),
            EditKind::SetTable => each(0..10, Edit::SetTable),
            EditKind::SetDropImpl => each(DropImpl::ALL, Edit::SetDropImpl),
            EditKind::SetFeature => {
                let active: Vec<FeatureId> = model.features.keys().copied().collect();
                let ids = prefer(active, FeatureId::all().collect(), rng);
                let id = *ids.choose(rng).expect("there are features");
                let versions = (0..id.feature().expected.len()).map(FeatureState::Version);
                each(versions.chain([FeatureState::Absent]), |to| Edit::SetFeature(id, to))
            }
            EditKind::SetOldValue => each(0..10, Edit::SetOldValue),
            EditKind::SetOldUse => each(OldUse::ALL, Edit::SetOldUse),
            EditKind::SetOptLevel => each(OptLevel::ALL, Edit::SetOptLevel),
            EditKind::SetDebugInfo => each(DebugInfo::ALL, Edit::SetDebugInfo),
            EditKind::SetPanic => each(PanicStrategy::ALL, Edit::SetPanic),
            EditKind::SetDEdition => each(Edition::ALL, Edit::SetDEdition),
            EditKind::SetDOutput => each(Output::ALL, Edit::SetDOutput),
            EditKind::SetEnvironment => each(0..10, Edit::SetEnvironment),
            EditKind::SetSplitDebugInfo => each(SplitDebugInfo::ALL, Edit::SetSplitDebugInfo),
            EditKind::SetCodegenFlag => each(CodegenFlag::ALL, Edit::SetCodegenFlag),
            EditKind::SetLto => each(Lto::ALL, Edit::SetLto),
            EditKind::SetFlow => each(Flow::ALL, Edit::SetFlow),
            EditKind::SetExtraCfg => each(ExtraCfg::ALL, Edit::SetExtraCfg),
            EditKind::SetCfgNames => each(CfgNames::ALL, Edit::SetCfgNames),
            EditKind::SetFeatureSite => each(FeatureSite::ALL, Edit::SetFeatureSite),
            EditKind::SetNesting => each(Nesting::ALL, Edit::SetNesting),
            EditKind::SetOldIdentity => each(OldIdentity::ALL, Edit::SetOldIdentity),
            EditKind::SetIslandValue => each(0..10, Edit::SetIslandValue),
            EditKind::SetIslandTarget => each(IslandTarget::available(), Edit::SetIslandTarget),
            EditKind::DamageCache => {
                let damages = each(crates_and(Damage::all()), |(krate, damage)| {
                    Edit::DamageCache(krate, damage)
                });
                with_change(damages, model, rng)
            }
            EditKind::InterruptBuild => {
                let interruptions = each(crates_and(KillPoint::ALL), |(krate, point)| {
                    Edit::InterruptBuild(krate, point)
                });
                with_change(interruptions, model, rng)
            }
            EditKind::BreakBackend => each(Crate::BUILD_ORDER, Edit::BreakBackend),
            EditKind::RepairBackend => each(model.broken_backend, Edit::RepairBackend),
            EditKind::Batch => {
                let themes: Vec<Theme> =
                    Theme::ALL.into_iter().filter(|theme| *theme != Theme::Batch).collect();
                let mut scratch = model.clone();
                let mut edits = Vec::new();
                for _ in 0..rng.random_range(2..=3) {
                    let edit = draw_edit(&themes, &scratch, rng);
                    scratch.apply(&edit).expect("a drawn edit applies");
                    edits.extend(edit.parts().into_iter().cloned());
                }
                vec![Edit::Batch(edits)]
            }
        }
    }
}

fn prefer<T>(preferred: Vec<T>, all: Vec<T>, rng: &mut StdRng) -> Vec<T> {
    match (&preferred[..], rng.random_bool(0.5)) {
        ([_, ..], true) => preferred,
        ([], _) | (_, false) => all,
    }
}

fn each<T>(values: impl IntoIterator<Item = T>, edit: impl Fn(T) -> Edit) -> Vec<Edit> {
    values.into_iter().map(edit).collect()
}

fn crates_and<T: Copy>(values: impl IntoIterator<Item = T>) -> Vec<(Crate, T)> {
    let values: Vec<T> = values.into_iter().collect();
    Crate::BUILD_ORDER
        .into_iter()
        .flat_map(|krate| values.iter().map(move |value| (krate, *value)))
        .collect()
}

fn with_change(disturbances: Vec<Edit>, model: &Model, rng: &mut StdRng) -> Vec<Edit> {
    if rng.random_bool(0.5) {
        return disturbances;
    }
    let changes_code = |theme: &Theme| match theme {
        Theme::Api
        | Theme::Dispatch
        | Theme::Codegen
        | Theme::Impls
        | Theme::Types
        | Theme::Features
        | Theme::Positions => true,
        Theme::Session | Theme::Recovery | Theme::Batch => false,
    };
    let themes: Vec<Theme> = Theme::ALL.into_iter().filter(changes_code).collect();
    let change = draw_edit(&themes, model, rng);
    each(disturbances, |disturbance| Edit::Batch(vec![change.clone(), disturbance]))
}
