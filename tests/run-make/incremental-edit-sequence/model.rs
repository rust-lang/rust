// ignore-tidy-file-linelength

use std::fmt::Write as _;
use std::num::NonZero;

use run_make_support::indexmap::{IndexMap, IndexSet};
use run_make_support::llvm_components_contain;
use run_make_support::rustc_hash::FxBuildHasher;

use crate::case::MirEmission;
use crate::features::{Expected, Feature, FeatureId, Needs};
use crate::graph::ASSERTION_ATTRIBUTE;
use crate::parse::{choices, parsed_enums};

pub(crate) type FxIndexMap<K, V> = IndexMap<K, V, FxBuildHasher>;
pub(crate) type FxIndexSet<T> = IndexSet<T, FxBuildHasher>;

pub(crate) const FIXED_FN: &str = "fn fixed::fixed";

const FIXED: &str = "#[inline(never)]\npub fn fixed(x: u32) -> u32 {\n    x ^ 3\n}\n";

const BROKEN_BACKEND_FN: &str =
    "#[inline(never)]\npub fn broken_backend() {\n    unsafe { std::arch::asm!(\"missing\") }\n}\n";

const GATES: &str = "#![feature(rustc_attrs, associated_type_defaults, negative_impls, auto_traits, \
    trait_alias, specialization, coroutines, coroutine_trait, gen_blocks, decl_macro)]\n\
    #![allow(internal_features, incomplete_features, unused_features)]\n";

const BLANKET_TAG: u32 = 20;

choices! {
    Crate { Island, P, A, Old, B, D, C }
    Visibility { Private, Public }
    Module { Root, Inner }
    Signature { Plain, Scaled }
    Inlining { Default, Inline }
    ScaledInstance { LocalToB, SharedFromA }
    FieldOrder { FirstSecond, SecondFirst }
    Tagged { First, Second, Third }
    Derive { Clone, Debug }
    MetadataState { Reused, Changed, Discarded }
    ImplOrder { Sorted, Reversed }
    ConvertOutput { U32, U64 }
    OpaqueType { U8, U32 }
    HeldState { Small, Large }
    Placement { Inline, OwnFile }
    Variants { Two, Three }
    DropImpl { Absent, Present }
    OptLevel { None, One, Two, Three, Size, MinSize }
    DebugInfo { None, LineTables, Limited, Full }
    SplitDebugInfo { Default, Off, Unpacked }
    CodegenFlag {
        Default,
        NoDebugAssertions,
        LegacyMangling,
        MoreMirOptimizations,
        FramePointers,
        NativeCpu,
    }
    Lto { Default, Thin, Fat }
    Flow { Build, CheckSharing, CheckApart }
    ExtraCfg { Absent, Present }
    CfgNames { Undeclared, Declared }
    FeatureSite { AAndB, AAndD, OldAndD }
    Nesting { Flat, Nested }
    OldIdentity { Old, Older }
    IslandTarget { Host, X86Linux, X86Windows, Wasm, Arm }
    PanicStrategy { Unwind, Abort }
    Edition { E2021, E2024 }
    Output { Library, LibraryAndDylib, LibraryAndRustDylib }
    OldUse { Absent, Present }
    CacheFile { DepGraph, QueryCache, WorkProducts }
    KillPoint { SessionCreated, GraphSaved, QueryCacheSaved, ObjectSaved }
    OverflowChecks { Enabled, Disabled }
    DeadCodeLint { Warn, Allow }
    TempFiles { Deleted, Kept }
    UnstableOptions { Disabled, Enabled }
    CodegenUnits { Default, One, Four }
    Threads { Default, Two }
}

parsed_enums! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    Impl {
        Direct(ty: Tagged),
        Marker(ty: Tagged),
        Blanket,
        Derive(ty: Tagged, derive: Derive),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    FeatureState {
        Absent,
        Version(version: usize),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    Damage {
        Deleted(file: CacheFile),
        Truncated(file: CacheFile),
        DeletedObject,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    Edit {
        SetValue(to: u32),
        SetSignature(to: Signature),
        SetInline(to: Inlining),
        SetPadding(to: u8),
        SetHeader(krate: Crate, to: u8),
        SetPreamble(to: u8),
        SetPrivateMarker(krate: Crate, to: u32),
        AddItem(item: u32, value: Item),
        RemoveItem(item: u32),
        SetVisibility(item: u32, to: Visibility),
        MoveItem(item: u32, to: Module),
        UseItem(item: u32, module: Module),
        UnuseItem(item: u32),
        AddMethod(id: u32),
        RemoveMethod(id: u32),
        SwapMethods(first: u32, second: u32),
        SetSaveTemps(to: TempFiles),
        SetUnstableOptions(to: UnstableOptions),
        SetCodegenUnits(to: CodegenUnits),
        SetThreads(to: Threads),
        SetOverflowChecks(to: OverflowChecks),
        SetDeadCodeLint(to: DeadCodeLint),
        SetGenericFactor(to: u32),
        SetScaledInstance(to: ScaledInstance),
        SetFieldOrder(to: FieldOrder),
        SetLimit(to: u32),
        SetMacroMultiplier(to: u32),
        AddImpl(added: Impl),
        RemoveImpl(removed: Impl),
        SetImplOrder(to: ImplOrder),
        SetStamp(to: u32),
        SetConvertOutput(to: ConvertOutput),
        SetOpaqueType(to: OpaqueType),
        SetHeldState(to: HeldState),
        SetPlacement(to: Placement),
        SetSplitHeader(to: u8),
        SetVariants(to: Variants),
        SetCapacity(to: u32),
        SetDefaultMethod(to: u32),
        SetTable(to: u32),
        SetDropImpl(to: DropImpl),
        SetFeature(id: FeatureId, to: FeatureState),
        SetOldValue(to: u32),
        SetOldUse(to: OldUse),
        SetOptLevel(to: OptLevel),
        SetDebugInfo(to: DebugInfo),
        SetPanic(to: PanicStrategy),
        SetDEdition(to: Edition),
        SetDOutput(to: Output),
        SetEnvironment(to: u32),
        SetSplitDebugInfo(to: SplitDebugInfo),
        SetCodegenFlag(to: CodegenFlag),
        SetLto(to: Lto),
        SetFlow(to: Flow),
        SetExtraCfg(to: ExtraCfg),
        SetCfgNames(to: CfgNames),
        SetFeatureSite(to: FeatureSite),
        SetNesting(to: Nesting),
        SetOldIdentity(to: OldIdentity),
        SetIslandValue(to: u32),
        SetIslandTarget(to: IslandTarget),
        DamageCache(krate: Crate, damage: Damage),
        InterruptBuild(krate: Crate, point: KillPoint),
        BreakBackend(krate: Crate),
        RepairBackend(krate: Crate),
        Batch(edits: Vec<Edit>),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CrateKind {
    ProcMacro,
    Library,
    Binary,
}

impl Crate {
    pub(crate) const BUILD_ORDER: [Crate; Crate::ALL.len()] = Crate::ALL;

    pub(crate) fn kind(self) -> CrateKind {
        match self {
            Crate::P => CrateKind::ProcMacro,
            Crate::Island | Crate::A | Crate::Old | Crate::B | Crate::D => CrateKind::Library,
            Crate::C => CrateKind::Binary,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Crate::Island => "island",
            Crate::P => "p",
            Crate::A => "a",
            Crate::Old => "a-old",
            Crate::B => "b",
            Crate::D => "d",
            Crate::C => "c",
        }
    }

    pub(crate) fn metadata_file(self) -> String {
        format!("lib{}.rmeta", self.name())
    }

    pub(crate) fn extern_name(self) -> &'static str {
        match self {
            Crate::Old => "a_old",
            krate => krate.name(),
        }
    }
}

impl MetadataState {
    pub(crate) fn name(self) -> &'static str {
        match self {
            MetadataState::Reused => "reused",
            MetadataState::Changed => "changed",
            MetadataState::Discarded => "discarded",
        }
    }

    pub(crate) fn cfg_name(self) -> String {
        format!("expect_{}", self.name())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Transition(NonZero<usize>);

impl Transition {
    pub(crate) const FIRST: Transition = Transition(NonZero::<usize>::MIN);

    pub(crate) fn next(self) -> Transition {
        Transition(self.0.checked_add(1).expect("a history has fewer than usize::MAX transitions"))
    }
}

impl std::fmt::Display for Transition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Item {
    pub(crate) visibility: Visibility,
    pub(crate) module: Module,
}

impl Tagged {
    fn direct_tag(self) -> u32 {
        match self {
            Tagged::First => 11,
            Tagged::Second => 12,
            Tagged::Third => 13,
        }
    }
}

impl Impl {
    pub(crate) fn all() -> impl Iterator<Item = Impl> {
        std::iter::once(Impl::Blanket).chain(Tagged::ALL.into_iter().flat_map(|ty| {
            let derives = Derive::ALL.into_iter().map(move |derive| Impl::Derive(ty, derive));
            [Impl::Direct(ty), Impl::Marker(ty)].into_iter().chain(derives)
        }))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Emission {
    Code,
    Metadata,
}

impl IslandTarget {
    pub(crate) fn triple(self) -> Option<&'static str> {
        match self {
            IslandTarget::Host => None,
            IslandTarget::X86Linux => Some("x86_64-unknown-linux-gnu"),
            IslandTarget::X86Windows => Some("i686-pc-windows-msvc"),
            IslandTarget::Wasm => Some("wasm32-unknown-unknown"),
            IslandTarget::Arm => Some("thumbv7m-none-eabi"),
        }
    }

    pub(crate) fn available() -> Vec<IslandTarget> {
        let is_available = |target: &IslandTarget| match target {
            IslandTarget::Host => true,
            IslandTarget::X86Linux | IslandTarget::X86Windows => llvm_components_contain("x86"),
            IslandTarget::Wasm => llvm_components_contain("webassembly"),
            IslandTarget::Arm => llvm_components_contain("arm"),
        };
        IslandTarget::ALL.into_iter().filter(is_available).collect()
    }
}

impl Damage {
    pub(crate) fn all() -> impl Iterator<Item = Damage> {
        CacheFile::ALL
            .into_iter()
            .flat_map(|file| [Damage::Deleted(file), Damage::Truncated(file)])
            .chain([Damage::DeletedObject])
    }
}

impl HeldState {
    fn elements(self) -> u32 {
        match self {
            HeldState::Small => 2,
            HeldState::Large => 16,
        }
    }
}

impl CacheFile {
    pub(crate) fn name(self) -> &'static str {
        match self {
            CacheFile::DepGraph => "dep-graph.bin",
            CacheFile::QueryCache => "query-cache.bin",
            CacheFile::WorkProducts => "work-products.bin",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EnvironmentUse {
    Read,
    Unread,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Session {
    pub(crate) tracked: TrackedFlags,
    pub(crate) untracked: UntrackedFlags,
    pub(crate) d_edition: Edition,
    pub(crate) d_output: Output,
    pub(crate) flow: Flow,
    pub(crate) lto: Lto,
    pub(crate) extra_cfg: ExtraCfg,
    pub(crate) cfg_names: CfgNames,
    pub(crate) island_target: IslandTarget,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct CrateFlags {
    pub(crate) tracked: TrackedFlags,
    pub(crate) untracked: UntrackedFlags,
    pub(crate) edition: Edition,
    pub(crate) output: Output,
    pub(crate) emission: Emission,
    pub(crate) lto: Lto,
    pub(crate) extra_cfg: ExtraCfg,
    pub(crate) cfg_names: CfgNames,
    pub(crate) target: IslandTarget,
}

impl Session {
    pub(crate) fn crate_flags(&self, krate: Crate) -> CrateFlags {
        let Session {
            tracked,
            untracked,
            d_edition,
            d_output,
            flow,
            lto,
            extra_cfg,
            cfg_names,
            island_target,
        } = *self;
        let tracked = TrackedFlags {
            unstable_options: match tracked.codegen_flag {
                CodegenFlag::LegacyMangling => UnstableOptions::Enabled,
                _ => tracked.unstable_options,
            },
            ..tracked
        };
        let flags = CrateFlags {
            tracked,
            untracked,
            edition: Edition::E2024,
            output: Output::Library,
            emission: match flow {
                Flow::Build => Emission::Code,
                Flow::CheckSharing | Flow::CheckApart => Emission::Metadata,
            },
            lto: Lto::Default,
            extra_cfg: ExtraCfg::Absent,
            cfg_names: CfgNames::Undeclared,
            target: IslandTarget::Host,
        };
        match krate {
            Crate::Island => {
                let tracked = TrackedFlags {
                    split_debug_info: SplitDebugInfo::Default,
                    codegen_flag: match tracked.codegen_flag {
                        CodegenFlag::NativeCpu => CodegenFlag::Default,
                        flag => flag,
                    },
                    ..tracked
                };
                CrateFlags { tracked, target: island_target, ..flags }
            }
            Crate::P => {
                let tracked = TrackedFlags {
                    debug_info: DebugInfo::None,
                    panic: PanicStrategy::Unwind,
                    ..tracked
                };
                CrateFlags { tracked, emission: Emission::Code, ..flags }
            }
            Crate::A | Crate::B => CrateFlags { extra_cfg, cfg_names, ..flags },
            Crate::Old => flags,
            Crate::D => CrateFlags { edition: d_edition, output: d_output, ..flags },
            Crate::C => {
                let tracked = TrackedFlags { debug_info: DebugInfo::None, ..tracked };
                CrateFlags { tracked, lto, ..flags }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TrackedFlags {
    pub(crate) overflow_checks: OverflowChecks,
    pub(crate) dead_code: DeadCodeLint,
    pub(crate) unstable_options: UnstableOptions,
    pub(crate) opt_level: OptLevel,
    pub(crate) debug_info: DebugInfo,
    pub(crate) split_debug_info: SplitDebugInfo,
    pub(crate) codegen_flag: CodegenFlag,
    pub(crate) panic: PanicStrategy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UntrackedFlags {
    pub(crate) save_temps: TempFiles,
    pub(crate) codegen_units: CodegenUnits,
    pub(crate) threads: Threads,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Runs { probe: String },
    Checks,
    Rejected { krate: Crate },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Model {
    pub(crate) value: u32,
    pub(crate) signature: Signature,
    pub(crate) inline: Inlining,
    pub(crate) padding: u8,
    pub(crate) headers: [u8; Crate::ALL.len()],
    pub(crate) preamble: u8,
    pub(crate) private_markers: [u32; Crate::ALL.len()],
    pub(crate) items: FxIndexMap<u32, Item>,
    pub(crate) b_uses: FxIndexMap<u32, Module>,
    pub(crate) methods: Vec<u32>,
    pub(crate) generic_factor: u32,
    pub(crate) scaled_instance: ScaledInstance,
    pub(crate) field_order: FieldOrder,
    pub(crate) limit: u32,
    pub(crate) macro_multiplier: u32,
    pub(crate) impls: FxIndexSet<Impl>,
    pub(crate) impl_order: ImplOrder,
    pub(crate) stamp: u32,
    pub(crate) convert_output: ConvertOutput,
    pub(crate) opaque_type: OpaqueType,
    pub(crate) held_state: HeldState,
    pub(crate) placement: Placement,
    pub(crate) split_header: u8,
    pub(crate) variants: Variants,
    pub(crate) capacity: u32,
    pub(crate) default_method: u32,
    pub(crate) table: u32,
    pub(crate) drop_impl: DropImpl,
    pub(crate) features: FxIndexMap<FeatureId, usize>,
    pub(crate) feature_site: FeatureSite,
    pub(crate) nesting: Nesting,
    pub(crate) old_identity: OldIdentity,
    pub(crate) island_value: u32,
    pub(crate) old_value: u32,
    pub(crate) old_use: OldUse,
    pub(crate) environment: u32,
    pub(crate) session: Session,
    pub(crate) broken_backend: Option<Crate>,
}

#[derive(Debug)]
pub(crate) struct Inapplicable;

const UNWINDING: [&str; 2] = ["unwinding", "panics"];

fn replace<T: PartialEq>(current: &mut T, to: T) -> Result<T, Inapplicable> {
    if *current == to {
        return Err(Inapplicable);
    }
    Ok(std::mem::replace(current, to))
}

impl Edit {
    pub(crate) fn parts(&self) -> Vec<&Edit> {
        match self {
            Edit::Batch(edits) => edits.iter().flat_map(Edit::parts).collect(),
            edit => vec![edit],
        }
    }
}

impl Model {
    pub(crate) fn initial() -> Self {
        Model {
            value: 1,
            signature: Signature::Plain,
            inline: Inlining::Default,
            padding: 0,
            headers: [0; Crate::ALL.len()],
            preamble: 0,
            private_markers: [0; Crate::ALL.len()],
            items: FxIndexMap::default(),
            b_uses: FxIndexMap::default(),
            methods: Vec::new(),
            generic_factor: 2,
            scaled_instance: ScaledInstance::LocalToB,
            field_order: FieldOrder::FirstSecond,
            limit: 4,
            macro_multiplier: 3,
            impls: FxIndexSet::default(),
            impl_order: ImplOrder::Sorted,
            stamp: 6,
            convert_output: ConvertOutput::U32,
            opaque_type: OpaqueType::U8,
            held_state: HeldState::Small,
            placement: Placement::Inline,
            split_header: 0,
            variants: Variants::Two,
            capacity: 3,
            default_method: 5,
            table: 8,
            drop_impl: DropImpl::Absent,
            features: FxIndexMap::default(),
            feature_site: FeatureSite::AAndB,
            nesting: Nesting::Flat,
            old_identity: OldIdentity::Old,
            island_value: 1,
            old_value: 30,
            old_use: OldUse::Absent,
            environment: 3,
            session: Session {
                d_edition: Edition::E2024,
                d_output: Output::Library,
                flow: Flow::Build,
                lto: Lto::Default,
                extra_cfg: ExtraCfg::Absent,
                cfg_names: CfgNames::Undeclared,
                island_target: IslandTarget::Host,
                tracked: TrackedFlags {
                    overflow_checks: OverflowChecks::Enabled,
                    dead_code: DeadCodeLint::Warn,
                    unstable_options: UnstableOptions::Disabled,
                    opt_level: OptLevel::None,
                    debug_info: DebugInfo::None,
                    split_debug_info: SplitDebugInfo::Default,
                    codegen_flag: CodegenFlag::Default,
                    panic: PanicStrategy::Unwind,
                },
                untracked: UntrackedFlags {
                    save_temps: TempFiles::Deleted,
                    codegen_units: CodegenUnits::Default,
                    threads: Threads::Default,
                },
            },
            broken_backend: None,
        }
    }

    pub(crate) fn connected() -> Self {
        Model {
            items: FxIndexMap::from_iter([(
                9,
                Item { visibility: Visibility::Public, module: Module::Root },
            )]),
            b_uses: FxIndexMap::from_iter([(9, Module::Root)]),
            methods: vec![8, 9],
            impls: FxIndexSet::from_iter([
                Impl::Direct(Tagged::First),
                Impl::Derive(Tagged::Second, Derive::Clone),
            ]),
            ..Model::initial()
        }
    }

    pub(crate) fn apply(&mut self, edit: &Edit) -> Result<Edit, Inapplicable> {
        let inverse = match edit {
            Edit::SetValue(to) => Edit::SetValue(replace(&mut self.value, *to)?),
            Edit::SetSignature(to) => Edit::SetSignature(replace(&mut self.signature, *to)?),
            Edit::SetInline(to) => Edit::SetInline(replace(&mut self.inline, *to)?),
            Edit::SetPadding(to) => Edit::SetPadding(replace(&mut self.padding, *to)?),
            Edit::SetHeader(krate, to) => {
                let current = &mut self.headers[*krate as usize];
                Edit::SetHeader(*krate, replace(current, *to)?)
            }
            Edit::SetPrivateMarker(Crate::Island | Crate::Old, _) => return Err(Inapplicable),
            Edit::SetPrivateMarker(krate, to) => {
                let current = &mut self.private_markers[*krate as usize];
                Edit::SetPrivateMarker(*krate, replace(current, *to)?)
            }
            Edit::AddItem(item, value) => match self.items.insert(*item, *value) {
                Some(_) => return Err(Inapplicable),
                None => Edit::RemoveItem(*item),
            },
            Edit::RemoveItem(item) => {
                Edit::AddItem(*item, self.items.shift_remove(item).ok_or(Inapplicable)?)
            }
            Edit::SetVisibility(item, to) => {
                let current = self.items.get_mut(item).ok_or(Inapplicable)?;
                Edit::SetVisibility(*item, replace(&mut current.visibility, *to)?)
            }
            Edit::MoveItem(item, to) => {
                let current = self.items.get_mut(item).ok_or(Inapplicable)?;
                Edit::MoveItem(*item, replace(&mut current.module, *to)?)
            }
            Edit::UseItem(item, module) => match self.b_uses.insert(*item, *module) {
                Some(_) => return Err(Inapplicable),
                None => Edit::UnuseItem(*item),
            },
            Edit::UnuseItem(item) => {
                Edit::UseItem(*item, self.b_uses.shift_remove(item).ok_or(Inapplicable)?)
            }
            Edit::AddMethod(id) => {
                if self.methods.contains(id) {
                    return Err(Inapplicable);
                }
                self.methods.push(*id);
                Edit::RemoveMethod(*id)
            }
            Edit::RemoveMethod(id) => match self.methods.pop() {
                Some(last) if last == *id => Edit::AddMethod(last),
                Some(_) | None => return Err(Inapplicable),
            },
            Edit::SwapMethods(first, second) => {
                if first == second {
                    return Err(Inapplicable);
                }
                let first_index = self.methods.iter().position(|method| method == first);
                let second_index = self.methods.iter().position(|method| method == second);
                let (Some(first_index), Some(second_index)) = (first_index, second_index) else {
                    return Err(Inapplicable);
                };
                self.methods.swap(first_index, second_index);
                Edit::SwapMethods(*first, *second)
            }
            Edit::SetSaveTemps(to) => {
                Edit::SetSaveTemps(replace(&mut self.session.untracked.save_temps, *to)?)
            }
            Edit::SetUnstableOptions(to) => {
                Edit::SetUnstableOptions(replace(&mut self.session.tracked.unstable_options, *to)?)
            }
            Edit::SetCodegenUnits(to) => {
                Edit::SetCodegenUnits(replace(&mut self.session.untracked.codegen_units, *to)?)
            }
            Edit::SetThreads(to) => {
                Edit::SetThreads(replace(&mut self.session.untracked.threads, *to)?)
            }
            Edit::SetOverflowChecks(to) => {
                Edit::SetOverflowChecks(replace(&mut self.session.tracked.overflow_checks, *to)?)
            }
            Edit::SetDeadCodeLint(to) => {
                Edit::SetDeadCodeLint(replace(&mut self.session.tracked.dead_code, *to)?)
            }
            Edit::SetGenericFactor(to) => {
                Edit::SetGenericFactor(replace(&mut self.generic_factor, *to)?)
            }
            Edit::SetScaledInstance(to) => {
                Edit::SetScaledInstance(replace(&mut self.scaled_instance, *to)?)
            }
            Edit::SetFieldOrder(to) => Edit::SetFieldOrder(replace(&mut self.field_order, *to)?),
            Edit::SetLimit(to) => Edit::SetLimit(replace(&mut self.limit, *to)?),
            Edit::SetMacroMultiplier(to) => {
                Edit::SetMacroMultiplier(replace(&mut self.macro_multiplier, *to)?)
            }
            Edit::AddImpl(added) => {
                if !self.impls.insert(*added) {
                    return Err(Inapplicable);
                }
                Edit::RemoveImpl(*added)
            }
            Edit::RemoveImpl(removed) => {
                Edit::AddImpl(self.impls.shift_take(removed).ok_or(Inapplicable)?)
            }
            Edit::SetImplOrder(to) => Edit::SetImplOrder(replace(&mut self.impl_order, *to)?),
            Edit::SetStamp(to) => Edit::SetStamp(replace(&mut self.stamp, *to)?),
            Edit::SetConvertOutput(to) => {
                Edit::SetConvertOutput(replace(&mut self.convert_output, *to)?)
            }
            Edit::SetOpaqueType(to) => Edit::SetOpaqueType(replace(&mut self.opaque_type, *to)?),
            Edit::SetHeldState(to) => Edit::SetHeldState(replace(&mut self.held_state, *to)?),
            Edit::SetPlacement(to) => Edit::SetPlacement(replace(&mut self.placement, *to)?),
            Edit::SetSplitHeader(to) => Edit::SetSplitHeader(replace(&mut self.split_header, *to)?),
            Edit::SetVariants(to) => Edit::SetVariants(replace(&mut self.variants, *to)?),
            Edit::SetCapacity(to) => Edit::SetCapacity(replace(&mut self.capacity, *to)?),
            Edit::SetDefaultMethod(to) => {
                Edit::SetDefaultMethod(replace(&mut self.default_method, *to)?)
            }
            Edit::SetTable(to) => Edit::SetTable(replace(&mut self.table, *to)?),
            Edit::SetDropImpl(to) => Edit::SetDropImpl(replace(&mut self.drop_impl, *to)?),
            Edit::SetFeature(id, to) => {
                let from = match to {
                    FeatureState::Absent => self.features.shift_remove(id),
                    FeatureState::Version(version) => self.features.insert(*id, *version),
                };
                let from = from.map_or(FeatureState::Absent, FeatureState::Version);
                if from == *to {
                    return Err(Inapplicable);
                }
                Edit::SetFeature(*id, from)
            }
            Edit::SetOldValue(to) => Edit::SetOldValue(replace(&mut self.old_value, *to)?),
            Edit::SetOldUse(to) => Edit::SetOldUse(replace(&mut self.old_use, *to)?),
            Edit::SetOptLevel(to) => {
                Edit::SetOptLevel(replace(&mut self.session.tracked.opt_level, *to)?)
            }
            Edit::SetDebugInfo(to) => {
                Edit::SetDebugInfo(replace(&mut self.session.tracked.debug_info, *to)?)
            }
            Edit::SetPanic(to) => Edit::SetPanic(replace(&mut self.session.tracked.panic, *to)?),
            Edit::SetDEdition(to) => Edit::SetDEdition(replace(&mut self.session.d_edition, *to)?),
            Edit::SetDOutput(to) => Edit::SetDOutput(replace(&mut self.session.d_output, *to)?),
            Edit::SetEnvironment(to) => Edit::SetEnvironment(replace(&mut self.environment, *to)?),
            Edit::SetPreamble(to) => Edit::SetPreamble(replace(&mut self.preamble, *to)?),
            Edit::SetSplitDebugInfo(to) => {
                Edit::SetSplitDebugInfo(replace(&mut self.session.tracked.split_debug_info, *to)?)
            }
            Edit::SetCodegenFlag(to) => {
                Edit::SetCodegenFlag(replace(&mut self.session.tracked.codegen_flag, *to)?)
            }
            Edit::SetLto(to) => Edit::SetLto(replace(&mut self.session.lto, *to)?),
            Edit::SetFlow(to) => Edit::SetFlow(replace(&mut self.session.flow, *to)?),
            Edit::SetExtraCfg(to) => Edit::SetExtraCfg(replace(&mut self.session.extra_cfg, *to)?),
            Edit::SetCfgNames(to) => Edit::SetCfgNames(replace(&mut self.session.cfg_names, *to)?),
            Edit::SetFeatureSite(to) => Edit::SetFeatureSite(replace(&mut self.feature_site, *to)?),
            Edit::SetNesting(to) => Edit::SetNesting(replace(&mut self.nesting, *to)?),
            Edit::SetOldIdentity(to) => Edit::SetOldIdentity(replace(&mut self.old_identity, *to)?),
            Edit::SetIslandValue(to) => Edit::SetIslandValue(replace(&mut self.island_value, *to)?),
            Edit::SetIslandTarget(to) => {
                Edit::SetIslandTarget(replace(&mut self.session.island_target, *to)?)
            }
            Edit::DamageCache(krate, damage) => Edit::DamageCache(*krate, *damage),
            Edit::InterruptBuild(krate, point) => Edit::InterruptBuild(*krate, *point),
            Edit::Batch(edits) => {
                let mut inverses =
                    edits.iter().map(|edit| self.apply(edit)).collect::<Result<Vec<Edit>, _>>()?;
                inverses.reverse();
                Edit::Batch(inverses)
            }
            Edit::BreakBackend(Crate::Island) => return Err(Inapplicable),
            Edit::BreakBackend(krate) => match self.broken_backend.replace(*krate) {
                Some(_) => return Err(Inapplicable),
                None => Edit::RepairBackend(*krate),
            },
            Edit::RepairBackend(krate) => match self.broken_backend.take() {
                Some(broken) if broken == *krate => Edit::BreakBackend(broken),
                Some(_) | None => return Err(Inapplicable),
            },
        };
        match self.session.tracked.panic {
            PanicStrategy::Unwind => {}
            PanicStrategy::Abort => {
                if self.features.keys().any(|id| UNWINDING.contains(&id.feature().name)) {
                    return Err(Inapplicable);
                }
            }
        }
        match (self.feature_site, self.old_use, self.session.d_edition) {
            (FeatureSite::AAndB, _, _)
            | (FeatureSite::AAndD, _, Edition::E2024)
            | (FeatureSite::OldAndD, OldUse::Present, Edition::E2024) => {}
            (FeatureSite::AAndD | FeatureSite::OldAndD, _, Edition::E2021)
            | (FeatureSite::OldAndD, OldUse::Absent, _) => return Err(Inapplicable),
        }
        self.items.sort_unstable_keys();
        self.b_uses.sort_unstable_keys();
        self.features.sort_unstable_keys();
        Ok(inverse)
    }

    fn render_item_fns(&self, source: &mut String, module: Module) {
        for (item, value) in &self.items {
            if value.module != module {
                continue;
            }
            let visibility = match value.visibility {
                Visibility::Private => "",
                Visibility::Public => "pub ",
            };
            writeln!(source, "{visibility}fn item_{item}() -> u32 {{\n    {}\n}}\n", 1u32 << item)
                .unwrap();
        }
    }

    fn render_impls(&self, source: &mut String) {
        source.push_str(
            "pub trait Tag {\n    fn tag(&self) -> u32;\n}\n\npub trait Marker {}\n\n\
             pub struct Derived<T>(pub std::marker::PhantomData<T>);\n\n\
             pub trait NotDerived {\n    fn is_clone(&self) -> u32 {\n        0\n    }\n    \
             fn is_debug(&self) -> u32 {\n        0\n    }\n}\n\n\
             impl<T> NotDerived for Derived<T> {}\n\n\
             impl<T: Clone> Derived<T> {\n    pub fn is_clone(&self) -> u32 {\n        1\n    }\n}\n\n\
             impl<T: std::fmt::Debug> Derived<T> {\n    pub fn is_debug(&self) -> u32 {\n        1\n    }\n}\n\n",
        );
        for ty in Tagged::ALL {
            let name = format!("{ty:?}");
            for derive in Derive::ALL {
                if self.impls.contains(&Impl::Derive(ty, derive)) {
                    writeln!(source, "#[derive({derive:?})]").unwrap();
                }
            }
            writeln!(
                source,
                "pub struct {name};\n\nimpl Tag for &{name} {{\n    fn tag(&self) -> u32 {{\n        {}\n    }}\n}}\n",
                ty.direct_tag() + 100
            )
            .unwrap();
        }
        let mut impls: Vec<Impl> = self.impls.iter().copied().collect();
        impls.sort_unstable();
        match self.impl_order {
            ImplOrder::Sorted => {}
            ImplOrder::Reversed => impls.reverse(),
        }
        for item in impls {
            match item {
                Impl::Direct(ty) => writeln!(
                    source,
                    "impl Tag for {ty:?} {{\n    fn tag(&self) -> u32 {{\n        {}\n    }}\n}}\n",
                    ty.direct_tag()
                )
                .unwrap(),
                Impl::Marker(ty) => {
                    writeln!(source, "impl Marker for {ty:?} {{}}\n").unwrap()
                }
                Impl::Blanket => writeln!(
                    source,
                    "impl<T: Marker> Tag for T {{\n    fn tag(&self) -> u32 {{\n        {BLANKET_TAG}\n    }}\n}}\n"
                )
                .unwrap(),
                Impl::Derive(..) => {}
            }
        }
    }

    fn render_impl_uses(source: &mut String, path: &str) {
        for ty in Tagged::ALL {
            let name = format!("{ty:?}");
            writeln!(
                source,
                "#[allow(non_snake_case)]\npub fn uses_{name}() -> [u32; 3] {{\n    \
                 let derived = {path}Derived::<{path}{name}>(std::marker::PhantomData);\n    \
                 [(&{path}{name}).tag(), derived.is_clone(), derived.is_debug()]\n}}\n"
            )
            .unwrap();
        }
    }

    pub(crate) fn identity(&self, krate: Crate) -> Option<OldIdentity> {
        match krate {
            Crate::Old => Some(self.old_identity),
            Crate::Island | Crate::P | Crate::A | Crate::B | Crate::D | Crate::C => None,
        }
    }

    pub(crate) fn direct_providers(&self, krate: Crate) -> &'static [Crate] {
        match (krate, self.old_use) {
            (Crate::Island | Crate::P | Crate::Old, _) => &[],
            (Crate::A, _) => &[Crate::P],
            (Crate::B, _) => &[Crate::A],
            (Crate::D, OldUse::Absent) => &[Crate::A],
            (Crate::D, OldUse::Present) => &[Crate::A, Crate::Old],
            (Crate::C, _) => &[Crate::B, Crate::D],
        }
    }

    pub(crate) fn upstream(&self, krate: Crate) -> Vec<Crate> {
        let mut upstream = Vec::new();
        let mut pending = self.direct_providers(krate).to_vec();
        while let Some(krate) = pending.pop() {
            pending.extend(self.direct_providers(krate));
            upstream.push(krate);
        }
        upstream.sort_unstable();
        upstream.dedup();
        upstream
    }

    pub(crate) fn outcome(&self, mir: MirEmission) -> Outcome {
        let generates_code = |krate: Crate| match self.session.crate_flags(krate).emission {
            Emission::Code => Some(krate),
            Emission::Metadata => None,
        };
        let mut rejected: Vec<Crate> =
            self.broken_backend.and_then(generates_code).into_iter().collect();
        for (id, version) in &self.features {
            let (provider, consumer) = self.feature_crates(*id);
            rejected.extend(match id.feature().expected[*version] {
                Expected::Prints(_) => None,
                Expected::ProviderRejected => Some(provider),
                Expected::ConsumerRejected => Some(consumer),
                Expected::ConsumerRejectedInCodegen => match mir {
                    MirEmission::Emitted => Some(consumer),
                    MirEmission::Omitted => generates_code(consumer),
                },
            });
        }
        let blanket = self.impls.contains(&Impl::Blanket);
        for ty in Tagged::ALL {
            let [direct, marker] =
                [Impl::Direct(ty), Impl::Marker(ty)].map(|item| self.impls.contains(&item));
            match (blanket, direct, marker) {
                (true, true, true) => rejected.push(Crate::A),
                (false, _, _) | (_, false, _) | (_, _, false) => {}
            }
        }
        for (item, module) in &self.b_uses {
            match self.items.get(item) {
                Some(Item { visibility: Visibility::Public, module: actual })
                    if actual == module => {}
                Some(Item { visibility: Visibility::Public | Visibility::Private, module: _ })
                | None => rejected.push(Crate::B),
            }
        }
        if let Some(krate) = rejected.into_iter().min() {
            return Outcome::Rejected { krate };
        }
        match self.session.flow {
            Flow::Build => {}
            Flow::CheckSharing | Flow::CheckApart => return Outcome::Checks,
        }
        let scale = match self.signature {
            Signature::Plain => 1,
            Signature::Scaled => 2,
        };
        let uses: u32 = self.b_uses.keys().map(|item| 1u32 << item).sum();
        let mut probe = format!(
            "value {}\nuses {uses}\nlocation {}\ngeneric {}\npair 7 9\nlimit {}\nmacro {}\n",
            self.value * scale + 1,
            u32::from(self.padding) + 2,
            5 * self.generic_factor,
            self.limit,
            3 * self.macro_multiplier
        );
        let converted = match self.convert_output {
            ConvertOutput::U32 => 4,
            ConvertOutput::U64 => 8,
        };
        let opaque = match self.opaque_type {
            OpaqueType::U8 => 1,
            OpaqueType::U32 => 4,
        };
        writeln!(
            probe,
            "stamp {}\nconverted {converted}\nopaque (5, {opaque})\ndiamond {} 16 {}",
            self.stamp,
            7 * self.generic_factor,
            self.held_state.elements() + 4
        )
        .unwrap();
        let mode_size = match self.variants {
            Variants::Two => 2,
            Variants::Three => 16,
        };
        let drops = match self.drop_impl {
            DropImpl::Absent => "false",
            DropImpl::Present => "true",
        };
        writeln!(
            probe,
            "split 2\nmode 4 {mode_size}\nstandard {}\ngreet {}\ntable {}\ndrops {drops}",
            self.capacity,
            self.default_method,
            self.table * 2
        )
        .unwrap();
        for ty in Tagged::ALL {
            let tag = if self.impls.contains(&Impl::Direct(ty)) {
                ty.direct_tag()
            } else if blanket && self.impls.contains(&Impl::Marker(ty)) {
                BLANKET_TAG
            } else {
                ty.direct_tag() + 100
            };
            let [clone, debug] = [Derive::Clone, Derive::Debug]
                .map(|derive| u32::from(self.impls.contains(&Impl::Derive(ty, derive))));
            let uses = [tag, clone, debug];
            writeln!(probe, "impls {ty:?} {uses:?} {uses:?}").unwrap();
        }
        let old = match self.old_use {
            OldUse::Absent => 0,
            OldUse::Present => self.old_value,
        };
        let extra = match self.session.extra_cfg {
            ExtraCfg::Absent => 0,
            ExtraCfg::Present => 11,
        };
        writeln!(probe, "old {old}\nenvironment {}\nextra {extra}", self.environment).unwrap();
        for (id, version) in &self.features {
            let Feature { name, expected, .. } = id.feature();
            match expected[*version] {
                Expected::Prints(printed) => writeln!(probe, "{name} {printed}").unwrap(),
                rejected => panic!("`{name}` was meant to be {rejected:?}"),
            }
        }
        for id in &self.methods {
            writeln!(probe, "method_{id} {id}").unwrap();
        }
        match self.session.d_output {
            Output::Library => {}
            Output::LibraryAndDylib | Output::LibraryAndRustDylib => {
                writeln!(probe, "exported {}", self.held_state.elements() + 4 + old).unwrap();
            }
        }
        Outcome::Runs { probe }
    }

    fn feature_crates(&self, id: FeatureId) -> (Crate, Crate) {
        match (self.feature_site, id.feature().needs()) {
            (FeatureSite::AAndB, _) => (Crate::A, Crate::B),
            (FeatureSite::AAndD, _) | (FeatureSite::OldAndD, Needs::A) => (Crate::A, Crate::D),
            (FeatureSite::OldAndD, Needs::AnyLibrary) => (Crate::Old, Crate::D),
        }
    }

    pub(crate) fn environment_use(&self, krate: Crate) -> EnvironmentUse {
        let readers = match krate {
            Crate::Island | Crate::P => &[][..],
            Crate::A => &[Crate::P, Crate::A][..],
            Crate::Old => &[Crate::Old],
            Crate::B => &[Crate::B],
            Crate::D => &[Crate::D],
            Crate::C => &[Crate::C],
        };
        let mut files = readers.iter().flat_map(|krate| self.files(*krate));
        match files.find(|(_, text)| text.contains("FUZZ_ENV")) {
            Some(_) => EnvironmentUse::Read,
            None => EnvironmentUse::Unread,
        }
    }

    pub(crate) fn files(&self, krate: Crate) -> Vec<(String, String)> {
        let mut files = vec![(format!("{}.rs", krate.name()), self.render(krate))];
        match krate {
            Crate::A => {
                match self.placement {
                    Placement::Inline => {}
                    Placement::OwnFile => {
                        files.push((String::from("split.rs"), self.render_split()));
                    }
                }
                for (id, version) in &self.features {
                    let texts = id.feature().files(*version);
                    files.extend(texts.map(|(path, text)| (path, text.to_owned())));
                }
            }
            Crate::Island | Crate::P | Crate::Old | Crate::B | Crate::D | Crate::C => {}
        }
        match krate {
            Crate::A | Crate::B | Crate::D => {
                files.push((format!("{}-fixed.rs", krate.name()), FIXED.to_owned()));
            }
            Crate::Island | Crate::P | Crate::Old | Crate::C => {}
        }
        files
    }

    fn render_split(&self) -> String {
        format!(
            "{}const ANCHOR: u32 = line!();\npub fn line() -> u32 {{\n    \
             std::panic::Location::caller().line() - ANCHOR\n}}\n",
            "// header\n".repeat(usize::from(self.split_header))
        )
    }

    fn render_language_features(&self, source: &mut String) {
        match self.placement {
            Placement::Inline => {
                writeln!(source, "pub mod split {{\n{}}}\n", self.render_split()).unwrap();
            }
            Placement::OwnFile => source.push_str("pub mod split;\n\n"),
        }
        let third = match self.variants {
            Variants::Two => "",
            Variants::Three => "    Wide(u64),\n",
        };
        writeln!(
            source,
            "pub enum Mode {{\n    Off,\n    On(u8),\n{third}}}\n\n\
             pub fn mode() -> Mode {{\n    Mode::On(4)\n}}\n\n\
             pub const CAPACITY: usize = {};\n\n\
             pub struct Buffer<const N: usize>(pub [u8; N]);\n\n\
             pub type Standard = Buffer<CAPACITY>;\n\n\
             pub trait Greet {{\n    fn greet(&self) -> u32 {{\n        {}\n    }}\n}}\n\n\
             pub static TABLE: [u32; 2] = [{}; 2];\n\n\
             pub struct Guard;\n",
            self.capacity, self.default_method, self.table
        )
        .unwrap();
        match self.drop_impl {
            DropImpl::Absent => {}
            DropImpl::Present => {
                source.push_str("impl Drop for Guard {\n    fn drop(&mut self) {}\n}\n\n");
            }
        }
    }

    pub(crate) fn render(&self, krate: Crate) -> String {
        let mut source = String::new();
        let private_marker = format!(
            "fn private_marker() -> u32 {{\n    {}\n}}\n",
            self.private_markers[krate as usize]
        );
        match krate {
            Crate::B => source.push_str(&"// preamble\n".repeat(usize::from(self.preamble))),
            Crate::Island | Crate::P | Crate::A | Crate::Old | Crate::D | Crate::C => {}
        }
        match krate.kind() {
            CrateKind::Library => {
                match krate {
                    Crate::Island => source.push_str(
                        "#![feature(no_core, lang_items, rustc_attrs, auto_traits)]\n\
                         #![allow(internal_features)]\n#![no_core]\n",
                    ),
                    _ => source.push_str(GATES),
                }
                match (krate, self.feature_site) {
                    (Crate::Old, FeatureSite::AAndB | FeatureSite::AAndD) => {
                        source.push_str("#![no_std]\n");
                    }
                    (Crate::Old, FeatureSite::OldAndD) => {}
                    (Crate::Island | Crate::P | Crate::A | Crate::B | Crate::D | Crate::C, _) => {}
                }
                for state in MetadataState::ALL {
                    writeln!(
                        source,
                        "#![{ASSERTION_ATTRIBUTE}(cfg = \"{}\", state = \"{}\")]",
                        state.cfg_name(),
                        state.name()
                    )
                    .unwrap();
                }
            }
            CrateKind::ProcMacro => source.push_str(
                "#![feature(rustc_attrs, proc_macro_tracked_env)]\n#![allow(internal_features)]\n",
            ),
            CrateKind::Binary => {
                source.push_str("#![feature(rustc_attrs)]\n#![allow(internal_features)]\n");
            }
        }
        source.push('\n');
        source.push_str(&"// header\n".repeat(usize::from(self.headers[krate as usize])));
        match krate {
            Crate::A | Crate::B | Crate::D => {
                writeln!(source, "#[path = \"{}-fixed.rs\"]\npub mod fixed;\n", krate.name())
                    .unwrap();
            }
            Crate::Island | Crate::P | Crate::Old | Crate::C => {}
        }
        match krate {
            Crate::Island => {
                writeln!(
                    source,
                    "#[lang = \"pointee_sized\"]\npub trait PointeeSized {{}}\n\n\
                     #[lang = \"meta_sized\"]\npub trait MetaSized: PointeeSized {{}}\n\n\
                     #[lang = \"sized\"]\npub trait Sized: MetaSized {{}}\n\n\
                     #[lang = \"copy\"]\npub trait Copy {{}}\n\nimpl Copy for u32 {{}}\n\n\
                     #[lang = \"freeze\"]\npub unsafe auto trait Freeze {{}}\n\n\
                     pub struct Pair {{\n    pub first: u8,\n    pub second: usize,\n}}\n\n\
                     pub fn second(pair: &Pair) -> usize {{\n    pair.second\n}}\n\n\
                     pub fn value() -> u32 {{\n    {}\n}}\n\n\
                     pub mod inner {{\n    pub fn value() -> u32 {{\n        crate::value()\n    }}\n}}",
                    self.island_value
                )
                .unwrap();
            }
            Crate::P => {
                writeln!(
                    source,
                    "extern crate proc_macro;\n\nuse proc_macro::TokenStream;\n\n\
                     #[proc_macro_derive(Stamp)]\npub fn stamp(input: TokenStream) -> TokenStream {{\n    \
                     let name = input.into_iter().skip_while(|token| token.to_string() != \"struct\").nth(1);\n    \
                     let name = name.unwrap();\n    \
                     format!(\"impl Stamped for {{name}} {{{{ fn stamp(&self) -> u32 {{{{ {} }}}} }}}}\")\n        \
                     .parse()\n        .unwrap()\n}}\n",
                    self.stamp
                )
                .unwrap();
                source.push_str(&private_marker);
                source.push('\n');
                if self.broken_backend == Some(Crate::P) {
                    source.push_str("#[used]\nstatic KEEP: fn() = broken_backend;\n\n");
                    source.push_str(&BROKEN_BACKEND_FN.replace("pub fn", "fn"));
                }
            }
            Crate::A => {
                source.push_str("const ANCHOR: u32 = line!();\n");
                for _ in 0..self.padding {
                    source.push('\n');
                }
                source.push_str("pub fn location() -> u32 {\n");
                source.push_str("    std::panic::Location::caller().line() - ANCHOR\n}\n\n");
                match self.inline {
                    Inlining::Default => {}
                    Inlining::Inline => source.push_str("#[inline]\n"),
                }
                match self.signature {
                    Signature::Plain => {
                        writeln!(source, "pub fn value() -> u32 {{\n    {}\n}}\n", self.value)
                            .unwrap();
                    }
                    Signature::Scaled => {
                        writeln!(
                            source,
                            "pub fn value(scale: u32) -> u32 {{\n    {} * scale\n}}\n",
                            self.value
                        )
                        .unwrap();
                    }
                }
                source.push_str(&private_marker);
                source.push('\n');
                self.render_item_fns(&mut source, Module::Root);
                if self.items.values().any(|item| item.module == Module::Inner) {
                    source.push_str("pub mod inner {\n");
                    self.render_item_fns(&mut source, Module::Inner);
                    source.push_str("}\n\n");
                }
                source.push_str("pub trait Shape {\n");
                for id in &self.methods {
                    writeln!(source, "    fn method_{id}(&self) -> u32;").unwrap();
                }
                source.push_str("}\n\nimpl Shape for u32 {\n");
                for id in &self.methods {
                    writeln!(source, "    fn method_{id}(&self) -> u32 {{\n        {id}\n    }}")
                        .unwrap();
                }
                source
                    .push_str("}\n\npub fn shape() -> Box<dyn Shape> {\n    Box::new(0u32)\n}\n\n");
                writeln!(
                    source,
                    "pub fn scaled<T: Into<u64>>(x: T) -> u64 {{\n    x.into() * {}\n}}\n",
                    self.generic_factor
                )
                .unwrap();
                match self.scaled_instance {
                    ScaledInstance::LocalToB => {}
                    ScaledInstance::SharedFromA => {
                        source.push_str("pub fn a_scaled() -> u64 {\n    scaled(3u32)\n}\n\n");
                    }
                }
                let fields = match self.field_order {
                    FieldOrder::FirstSecond => "    pub first: u8,\n    pub second: u64,\n",
                    FieldOrder::SecondFirst => "    pub second: u64,\n    pub first: u8,\n",
                };
                writeln!(
                    source,
                    "#[repr(C)]\n#[derive(Clone, Copy)]\npub struct Pair {{\n{fields}}}\n"
                )
                .unwrap();
                writeln!(source, "pub const LIMIT: u32 = {};\n", self.limit).unwrap();
                source.push_str("#[macro_export]\nmacro_rules! scaled_by {\n    ($e:expr) => {\n");
                writeln!(source, "        $e * {}\n    }};\n}}\n", self.macro_multiplier).unwrap();
                source.push_str(
                    "pub trait Stamped {\n    fn stamp(&self) -> u32;\n}\n\n\
                     #[derive(p::Stamp)]\npub struct Stampee;\n\n\
                     pub trait Convert {\n    type Out;\n    fn convert(self) -> Self::Out;\n}\n\n\
                     pub struct Wrap<T>(pub T);\n\n",
                );
                let out = match self.convert_output {
                    ConvertOutput::U32 => "u32",
                    ConvertOutput::U64 => "u64",
                };
                writeln!(
                    source,
                    "impl<T: Into<u32>> Convert for Wrap<T> {{\n    type Out = {out};\n    \
                     fn convert(self) -> {out} {{\n        self.0.into() as {out}\n    }}\n}}\n"
                )
                .unwrap();
                let opaque = match self.opaque_type {
                    OpaqueType::U8 => "u8",
                    OpaqueType::U32 => "u32",
                };
                writeln!(
                    source,
                    "pub fn opaque() -> impl Copy + Into<u64> {{\n    5{opaque}\n}}\n\n\
                     pub async fn later(x: u32) -> u32 {{\n    let held = [1u32; {}];\n    \
                     std::future::ready(()).await;\n    held.iter().sum::<u32>() + x\n}}\n",
                    self.held_state.elements()
                )
                .unwrap();
                source.push_str(
                    "#[cfg(extra)]\npub fn extra() -> u32 {\n    1\n}\n\n\
                     #[cfg(not(extra))]\npub fn extra() -> u32 {\n    0\n}\n\n\
                     #[cfg(extra)]\npub struct OnlyWithExtra(pub u64);\n\n",
                );
                self.render_language_features(&mut source);
                self.render_impls(&mut source);
                Self::render_impl_uses(&mut source, "");
                if self.broken_backend == Some(Crate::A) {
                    source.push_str(BROKEN_BACKEND_FN);
                }
            }
            Crate::Old => {
                writeln!(source, "pub fn value() -> u32 {{\n    {}\n}}\n", self.old_value).unwrap();
                if self.broken_backend == Some(Crate::Old) {
                    source.push_str(&BROKEN_BACKEND_FN.replace("std::arch", "core::arch"));
                }
            }
            Crate::B => {
                source.push_str(
                    "extern crate a;\n\npub use a::{LIMIT, Shape, location, scaled_by, shape};\n\
                     pub use a::{uses_First as a_First, uses_Second as a_Second, uses_Third as a_Third};\n\
                     #[allow(unused_imports)]\nuse a::{NotDerived, Tag};\n\n",
                );
                Self::render_impl_uses(&mut source, "a::");
                source.push_str(
                    "#[cfg(extra)]\nfn own_extra() -> u32 {\n    \
                     10 * u32::from(std::mem::size_of::<a::OnlyWithExtra>() == 8)\n}\n\n\
                     #[cfg(not(extra))]\nfn own_extra() -> u32 {\n    0\n}\n\n\
                     pub fn extra() -> u32 {\n    a::extra() + own_extra()\n}\n\n",
                );
                source.push_str("pub fn generic() -> u64 {\n    a::scaled(5u32)\n}\n\n");
                source.push_str(
                    "pub fn stamp() -> u32 {\n    a::Stamped::stamp(&a::Stampee)\n}\n\n\
                     pub fn converted() -> usize {\n    \
                     std::mem::size_of_val(&a::Convert::convert(a::Wrap(3u8)))\n}\n\n\
                     pub fn opaque() -> (u64, usize) {\n    let value = a::opaque();\n    \
                     (value.into(), std::mem::size_of_val(&value))\n}\n\n",
                );
                source.push_str(
                    "pub fn split() -> u32 {\n    a::split::line()\n}\n\n\
                     pub fn mode() -> (u8, usize) {\n    let mode = match a::mode() {\n        \
                     a::Mode::Off => 0,\n        a::Mode::On(value) => value,\n        _ => 9,\n    };\n    \
                     (mode, std::mem::size_of::<a::Mode>())\n}\n\n\
                     pub fn standard() -> usize {\n    std::mem::size_of::<a::Standard>()\n}\n\n\
                     struct Greeter;\n\nimpl a::Greet for Greeter {}\n\n\
                     pub fn greet() -> u32 {\n    a::Greet::greet(&Greeter)\n}\n\n\
                     pub fn table() -> u32 {\n    a::TABLE.iter().sum()\n}\n\n\
                     pub fn drops() -> bool {\n    let guard = Some(a::Guard);\n    \
                     std::mem::needs_drop::<a::Guard>() && guard.is_some()\n}\n\n",
                );
                source.push_str(
                    "pub fn pair() -> a::Pair {\n    a::Pair { first: 7, second: 9 }\n}\n\n",
                );
                let call = match self.signature {
                    Signature::Plain => "a::value()",
                    Signature::Scaled => "a::value(2)",
                };
                writeln!(source, "pub fn value() -> u32 {{\n    {call} + 1\n}}\n").unwrap();
                source.push_str("pub fn uses() -> u32 {\n    0");
                for (item, module) in &self.b_uses {
                    let path = match module {
                        Module::Root => format!("a::item_{item}()"),
                        Module::Inner => format!("a::inner::item_{item}()"),
                    };
                    write!(source, " + {path}").unwrap();
                }
                source.push_str("\n}\n\n");
                source.push_str(&private_marker);
                if self.broken_backend == Some(Crate::B) {
                    source.push('\n');
                    source.push_str(BROKEN_BACKEND_FN);
                }
            }
            Crate::D => {
                let old = match self.old_use {
                    OldUse::Absent => "0",
                    OldUse::Present => "a_old::value()",
                };
                writeln!(source, "pub fn old() -> u32 {{\n    {old}\n}}\n").unwrap();
                source.push_str(
                    "pub fn environment() -> &'static str {\n    env!(\"FUZZ_ENV\")\n}\n\n\
                     #[unsafe(no_mangle)]\npub extern \"C\" fn d_exported() -> u32 {\n    \
                     polled() + old()\n}\n\n",
                );
                source.push_str(
                    "pub fn generic() -> u64 {\n    a::scaled(7u32)\n}\n\n\
                     pub fn sum(pair: a::Pair) -> u64 {\n    u64::from(pair.first) + pair.second\n}\n\n\
                     pub fn polled() -> u32 {\n    let mut future = std::pin::pin!(a::later(4));\n    \
                     let mut context = std::task::Context::from_waker(std::task::Waker::noop());\n    \
                     match std::future::Future::poll(future.as_mut(), &mut context) {\n        \
                     std::task::Poll::Ready(value) => value,\n        \
                     std::task::Poll::Pending => 0,\n    }\n}\n\n",
                );
                source.push_str(&private_marker);
                if self.broken_backend == Some(Crate::D) {
                    source.push('\n');
                    source.push_str(BROKEN_BACKEND_FN);
                }
            }
            Crate::C => {
                source.push_str("extern crate b;\n\nmod probe {\n");
                source.push_str("    pub fn report(shape: &dyn b::Shape) {\n");
                if self.methods.is_empty() {
                    source.push_str("        let _ = shape;\n");
                }
                for id in &self.methods {
                    writeln!(
                        source,
                        "        println!(\"method_{id} {{}}\", shape.method_{id}());"
                    )
                    .unwrap();
                }
                source.push_str("    }\n}\n\nfn main() {\n");
                if self.broken_backend == Some(Crate::C) {
                    source.push_str("    unsafe { std::arch::asm!(\"missing\") }\n");
                }
                source.push_str("    let shape = b::shape();\n");
                source.push_str("    println!(\"value {}\", b::value());\n");
                source.push_str("    println!(\"uses {}\", b::uses());\n");
                source.push_str("    println!(\"location {}\", b::location());\n");
                source.push_str("    println!(\"generic {}\", b::generic());\n");
                source.push_str("    let pair = b::pair();\n");
                source.push_str("    println!(\"pair {} {}\", pair.first, pair.second);\n");
                source.push_str("    println!(\"limit {}\", b::LIMIT);\n");
                source.push_str("    println!(\"macro {}\", b::scaled_by!(3));\n");
                source.push_str("    println!(\"stamp {}\", b::stamp());\n");
                source.push_str("    println!(\"converted {}\", b::converted());\n");
                source.push_str("    println!(\"opaque {:?}\", b::opaque());\n");
                source.push_str(
                    "    println!(\"diamond {} {} {}\", d::generic(), d::sum(pair), d::polled());\n",
                );
                source.push_str(
                    "    println!(\"split {}\", b::split());\n    \
                     println!(\"mode {} {}\", b::mode().0, b::mode().1);\n    \
                     println!(\"standard {}\", b::standard());\n    \
                     println!(\"greet {}\", b::greet());\n    \
                     println!(\"table {}\", b::table());\n    \
                     println!(\"drops {}\", b::drops());\n",
                );
                for ty in Tagged::ALL {
                    let name = format!("{ty:?}");
                    writeln!(
                        source,
                        "    println!(\"impls {name} {{:?}} {{:?}}\", b::a_{name}(), b::uses_{name}());"
                    )
                    .unwrap();
                }
                source.push_str("    println!(\"old {}\", d::old());\n");
                source.push_str("    println!(\"environment {}\", d::environment());\n");
                source.push_str("    println!(\"extra {}\", b::extra());\n");
                for id in self.features.keys() {
                    let name = id.feature().name;
                    let (_, consumer) = self.feature_crates(*id);
                    let consumer = consumer.name();
                    writeln!(
                        source,
                        "    println!(\"{name} {{:?}}\", {consumer}::{name}::probe());"
                    )
                    .unwrap();
                }
                source.push_str("    probe::report(shape.as_ref());\n}\n\n");
                source.push_str(&private_marker);
            }
        }
        match krate {
            Crate::P | Crate::A | Crate::Old | Crate::B | Crate::D => {
                source.push('\n');
                for (id, version) in &self.features {
                    let feature = id.feature();
                    let (provider, consumer) = self.feature_crates(*id);
                    source.push_str(&match krate {
                        Crate::P => feature.render_macros(*version),
                        _ if krate == provider => feature.render_provider(*version),
                        _ if krate == consumer => {
                            feature.render_consumer(*version, provider.extern_name(), self.nesting)
                        }
                        _ => String::new(),
                    });
                }
            }
            Crate::Island | Crate::C => {}
        }
        source
    }
}
