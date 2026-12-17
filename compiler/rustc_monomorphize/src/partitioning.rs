//! Partitioning Codegen Units for Incremental Compilation
//! ======================================================
//!
//! The task of this module is to take the complete set of monomorphizations of
//! a crate and produce a set of codegen units from it, where a codegen unit
//! is a named set of (mono-item, linkage) pairs. That is, this module
//! decides which monomorphization appears in which codegen units with which
//! linkage. The following paragraphs describe some of the background on the
//! partitioning scheme.
//!
//! The most important opportunity for saving on compilation time with
//! incremental compilation is to avoid re-codegenning and re-optimizing code.
//! Since the unit of codegen and optimization for LLVM is "modules" or, how
//! we call them "codegen units", the particulars of how much time can be saved
//! by incremental compilation are tightly linked to how the output program is
//! partitioned into these codegen units prior to passing it to LLVM --
//! especially because we have to treat codegen units as opaque entities once
//! they are created: There is no way for us to incrementally update an existing
//! LLVM module and so we have to build any such module from scratch if it was
//! affected by some change in the source code.
//!
//! From that point of view it would make sense to maximize the number of
//! codegen units by, for example, putting each function into its own module.
//! That way only those modules would have to be re-compiled that were actually
//! affected by some change, minimizing the number of functions that could have
//! been re-used but just happened to be located in a module that is
//! re-compiled.
//!
//! However, since LLVM optimization does not work across module boundaries,
//! using such a highly granular partitioning would lead to very slow runtime
//! code since it would effectively prohibit inlining and other inter-procedure
//! optimizations. We want to avoid that as much as possible.
//!
//! Thus we end up with a trade-off: The bigger the codegen units, the better
//! LLVM's optimizer can do its work, but also the smaller the compilation time
//! reduction we get from incremental compilation.
//!
//! Ideally, we would create a partitioning such that there are few big codegen
//! units with few interdependencies between them. For now though, we use the
//! following heuristic to determine the partitioning:
//!
//! - There are two codegen units for every source-level module:
//! - One for "stable", that is non-generic, code
//! - One for more "volatile" code, i.e., monomorphized instances of functions
//!   defined in that module
//!
//! In order to see why this heuristic makes sense, let's take a look at when a
//! codegen unit can get invalidated:
//!
//! 1. The most straightforward case is when the BODY of a function or global
//! changes. Then any codegen unit containing the code for that item has to be
//! re-compiled. Note that this includes all codegen units where the function
//! has been inlined.
//!
//! 2. The next case is when the SIGNATURE of a function or global changes. In
//! this case, all codegen units containing a REFERENCE to that item have to be
//! re-compiled. This is a superset of case 1.
//!
//! 3. The final and most subtle case is when a REFERENCE to a generic function
//! is added or removed somewhere. Even though the definition of the function
//! might be unchanged, a new REFERENCE might introduce a new monomorphized
//! instance of this function which has to be placed and compiled somewhere.
//! Conversely, when removing a REFERENCE, it might have been the last one with
//! that particular set of generic arguments and thus we have to remove it.
//!
//! From the above we see that just using one codegen unit per source-level
//! module is not such a good idea, since just adding a REFERENCE to some
//! generic item somewhere else would invalidate everything within the module
//! containing the generic item. The heuristic above reduces this detrimental
//! side-effect of references a little by at least not touching the non-generic
//! code of the module.
//!
//! A Note on Inlining
//! ------------------
//! As briefly mentioned above, in order for LLVM to be able to inline a
//! function call, the body of the function has to be available in the LLVM
//! module where the call is made. This has a few consequences for partitioning:
//!
//! - The partitioning algorithm has to take care of placing functions into all
//!   codegen units where they should be available for inlining. It also has to
//!   decide on the correct linkage for these functions.
//!
//! - The partitioning algorithm has to know which functions are likely to get
//!   inlined, so it can distribute function instantiations accordingly. Since
//!   there is no way of knowing for sure which functions LLVM will decide to
//!   inline in the end, we apply a heuristic here: Only functions marked with
//!   `#[inline]` are considered for inlining by the partitioner. The current
//!   implementation will not try to determine if a function is likely to be
//!   inlined by looking at the functions definition.
//!
//! Note though that as a side-effect of creating a codegen units per
//! source-level module, functions from the same module will be available for
//! inlining, even when they are not marked `#[inline]`.

use std::cmp;
use std::collections::hash_map::Entry;
use std::fs::{self, File};
use std::hash::Hasher;
use std::io::Write;
use std::path::{Path, PathBuf};

use rustc_attr_ir::lang_items::LangItem;
use rustc_attr_ir::{InlineAttr, Linkage};
use rustc_data_structures::either::Either;
use rustc_data_structures::fingerprint::Fingerprint;
use rustc_data_structures::fx::{FxHashSet, FxIndexMap, FxIndexSet};
use rustc_data_structures::stable_hash::StableHasher;
use rustc_data_structures::sync::{par_join, par_map};
use rustc_data_structures::unord::{UnordMap, UnordSet};
use rustc_hashes::Hash64;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, DefIdSet, LOCAL_CRATE};
use rustc_hir::definitions::DefPathDataName;
use rustc_middle::dep_graph::{DepKind, DepNode};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::middle::exported_symbols::{SymbolExportInfo, SymbolExportLevel};
use rustc_middle::mir::StatementKind;
use rustc_middle::mono::{
    CodegenUnit, CodegenedDefs, CollectionMode, InstantiationMode, MonoGraph, MonoItem,
    MonoItemData, MonoItemPartitions, MonoItemPlacementInfo, Visibility,
};
use rustc_middle::ty::print::{characteristic_def_id_of_type, with_no_trimmed_paths};
use rustc_middle::ty::{self, InstanceKind, ShimKind, TyCtxt};
use rustc_middle::util::Providers;
use rustc_session::CodegenUnits;
use rustc_session::config::{DumpMonoStatsFormat, SwitchWithOptPath};
use rustc_span::{Symbol, bug};
use rustc_target::spec::SymbolVisibility;
use tracing::debug;

use crate::collector::{self, MonoItemCollectionStrategy, UsageMap};
use crate::diagnostics::{CouldntDumpMonoStats, SymbolAlreadyDefined};
use crate::graph_checks::target_specific_checks;

struct PartitioningCx<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    usage_map: &'a UsageMap<'tcx>,
}

struct PlacedMonoItems<'tcx> {
    /// The codegen units, sorted by name to make things deterministic.
    codegen_units: Vec<CodegenUnit<'tcx>>,

    internalization_candidates: UnordSet<MonoItem<'tcx>>,
}

// The output CGUs are sorted by name.
fn partition<'tcx>(
    tcx: TyCtxt<'tcx>,
    mono_items: &[MonoItem<'tcx>],
    usage_map: &UsageMap<'tcx>,
) -> Vec<CodegenUnit<'tcx>> {
    let _prof_timer = tcx.prof.generic_activity("cgu_partitioning");

    let cx = &PartitioningCx { tcx, usage_map };

    // Place all mono items into a codegen unit. `place_mono_items` is
    // responsible for initializing the CGU size estimates.
    let placed = {
        let _prof_timer = tcx.prof.generic_activity("cgu_partitioning_place_items");
        let placed = place_mono_items(cx, mono_items);

        debug_dump(tcx, "PLACE", &placed.codegen_units);

        placed
    };
    partition_placed(cx, placed)
}

/// Experimental incremental partitioning: the CGUs placed by `place_mono_items_incr` are stored
/// in the graph. This does what `merge_codegen_units` and `internalize_symbols` do, but only
/// with the numbers of the items.
fn partition_from_graph<'tcx>(
    tcx: TyCtxt<'tcx>,
    graph: &'tcx MonoGraph<'tcx>,
) -> Vec<CodegenUnit<'tcx>> {
    let _prof_timer = tcx.prof.generic_activity("cgu_partitioning");
    struct Cgu {
        name: Symbol,
        members: FxIndexSet<u32>,
        size: usize,
    }
    let info = |node: u32| graph.info[node as usize].as_ref().unwrap();
    let size = |members: &FxIndexSet<u32>| members.iter().map(|&m| info(m).size_estimate).sum();
    let mut cgus: Vec<Cgu> = graph
        .cgus
        .iter()
        .map(|(name, members)| {
            let members = members.iter().copied().collect();
            Cgu { name: *name, size: size(&members), members }
        })
        .collect();

    // See `merge_codegen_units` for the reasoning.
    let mut cgu_contents: UnordMap<Symbol, Vec<Symbol>> =
        cgus.iter().map(|cgu| (cgu.name, vec![cgu.name])).collect();
    let max_codegen_units = tcx.max_codegen_units(());
    while cgus.len() > max_codegen_units {
        cgus.sort_by_key(|cgu| cmp::Reverse(cgu.size));
        let dst = &cgus[max_codegen_units - 1];
        let (mut max_overlap, mut max_overlap_i) = (0, max_codegen_units);
        for (i, src) in cgus.iter().enumerate().skip(max_codegen_units) {
            if src.size <= max_overlap {
                break;
            }
            let (few, many) = if dst.members.len() <= src.members.len() {
                (&dst.members, &src.members)
            } else {
                (&src.members, &dst.members)
            };
            let overlap = few
                .iter()
                .filter(|&&m| info(m).inlined && many.contains(&m))
                .map(|&m| info(m).size_estimate)
                .sum();
            if overlap > max_overlap {
                max_overlap = overlap;
                max_overlap_i = i;
            }
        }
        let src = cgus.swap_remove(max_overlap_i);
        let dst = &mut cgus[max_codegen_units - 1];
        dst.members.extend(src.members);
        dst.size = size(&dst.members);
        let mut consumed = cgu_contents.remove(&src.name).unwrap();
        cgu_contents.get_mut(&dst.name).unwrap().append(&mut consumed);
    }

    // See `internalize_symbols`.
    let mut internal = vec![false; graph.items.len()];
    if !tcx.sess.link_dead_code() {
        for (internal, info) in internal.iter_mut().zip(&graph.info) {
            *internal = info.is_some_and(|info| info.is_internalization_candidate());
        }
        if cgus.len() > 1 && internal.contains(&true) {
            const NOWHERE: u32 = u32::MAX;
            const MULTIPLE: u32 = u32::MAX - 1;
            let mut placement = vec![NOWHERE; graph.items.len()];
            for (i, cgu) in cgus.iter().enumerate() {
                for &m in &cgu.members {
                    let p = &mut placement[m as usize];
                    *p = if *p == NOWHERE { i as u32 } else { MULTIPLE };
                }
            }
            for slot in graph.slots.iter().filter(|slot| slot.mode == CollectionMode::UsedItems) {
                let user = placement[slot.node as usize];
                for &used in &slot.used {
                    if user != NOWHERE && user != placement[used as usize] {
                        internal[used as usize] = false;
                    }
                }
            }
        }
        for (node, internal) in internal.iter_mut().enumerate().filter(|(_, internal)| **internal) {
            if let MonoItem::Fn(instance) = graph.items.get(node as u32) {
                let flags = tcx.codegen_instance_attrs(instance.def).flags;
                *internal = !flags.contains(CodegenFnAttrFlags::NAKED);
            }
        }
    }

    let mut codegen_units: Vec<_> = cgus
        .into_iter()
        .map(|cgu| {
            let members = cgu.members.into_iter().map(|m| {
                let mut data = info(m).data();
                if internal[m as usize] {
                    data.linkage = Linkage::Internal;
                    data.visibility = Visibility::Default;
                }
                (m, data)
            });
            CodegenUnit::new_lazy(cgu.name, &graph.items, members.collect(), cgu.size)
        })
        .collect();
    name_merged_codegen_units(tcx, &mut codegen_units, cgu_contents);
    if tcx.sess.instrument_coverage() {
        mark_code_coverage_dead_code_cgu(&mut codegen_units);
    }
    debug_dump(tcx, "INCREMENTAL", &codegen_units);
    codegen_units
}

fn partition_placed<'tcx>(
    cx: &PartitioningCx<'_, 'tcx>,
    placed: PlacedMonoItems<'tcx>,
) -> Vec<CodegenUnit<'tcx>> {
    let tcx = cx.tcx;
    let PlacedMonoItems { mut codegen_units, internalization_candidates } = placed;

    // Merge until we don't exceed the max CGU count.
    // `merge_codegen_units` is responsible for updating the CGU size
    // estimates.
    {
        let _prof_timer = tcx.prof.generic_activity("cgu_partitioning_merge_cgus");
        merge_codegen_units(cx, &mut codegen_units);
        debug_dump(tcx, "MERGE", &codegen_units);
    }

    // Make as many symbols "internal" as possible, so LLVM has more freedom to
    // optimize.
    if !tcx.sess.link_dead_code() {
        let _prof_timer = tcx.prof.generic_activity("cgu_partitioning_internalize_symbols");
        internalize_symbols(cx, &mut codegen_units, internalization_candidates);

        debug_dump(tcx, "INTERNALIZE", &codegen_units);
    }

    // Mark one CGU for dead code, if necessary.
    if tcx.sess.instrument_coverage() {
        mark_code_coverage_dead_code_cgu(&mut codegen_units);
    }

    // Ensure CGUs are sorted by name, so that we get deterministic results.
    if !codegen_units.is_sorted_by(|a, b| a.name().as_str() <= b.name().as_str()) {
        let mut names = String::new();
        for cgu in codegen_units.iter() {
            names += &format!("- {}\n", cgu.name());
        }
        bug!("unsorted CGUs:\n{names}");
    }

    codegen_units
}

/// The `mono_item_placement_info` query: everything `place_mono_items` computes per item.
fn mono_item_placement_info<'tcx>(
    tcx: TyCtxt<'tcx>,
    item: MonoItem<'tcx>,
) -> MonoItemPlacementInfo {
    let size_estimate = item.size_estimate(tcx);
    let symbol_hash = {
        let mut hasher = StableHasher::new();
        hasher.write(item.symbol_name(tcx).name.as_bytes());
        hasher.finish::<Hash64>().as_u64().max(1)
    };
    if item.instantiation_mode(tcx) == InstantiationMode::LocalCopy {
        return MonoItemPlacementInfo {
            inlined: true,
            cgu_name: None,
            linkage: Linkage::Internal,
            visibility: Visibility::Default,
            can_be_internalized: false,
            size_estimate,
            symbol_hash,
            exportable_generic: false,
        };
    }
    let can_export_generics = tcx.local_crate_exports_generics();
    let always_export_generics = can_export_generics && tcx.sess.opts.share_generics();
    let is_volatile = tcx.sess.opts.incremental.is_some() && item.is_generic_fn();
    let cgu_name = match characteristic_def_id_of_mono_item(tcx, item) {
        Some(def_id) => {
            compute_codegen_unit_name(tcx, def_id, is_volatile, &mut UnordMap::default())
        }
        None => fallback_cgu_name(tcx),
    };
    let mut can_be_internalized = true;
    let (linkage, visibility) = mono_item_linkage_and_visibility(
        tcx,
        &item,
        &mut can_be_internalized,
        can_export_generics,
        always_export_generics,
    );
    let exportable_generic =
        can_export_generics && linkage == Linkage::External && item.is_exportable_generic(tcx);
    MonoItemPlacementInfo {
        inlined: false,
        cgu_name: Some(cgu_name),
        linkage,
        visibility,
        can_be_internalized,
        size_estimate,
        symbol_hash,
        exportable_generic,
    }
}

/// Experimental incremental placement (`-Zincremental-mono-items`). Updates `graph.info` and
/// `graph.cgus` (the CGUs before merging), keeping the CGUs none of whose members changed.
/// Produces what `place_mono_items` produces, except for the order of the items in a CGU.
/// Returns whether anything changed.
///
/// A member changed if it is new, its placement info changed, or its used edges changed. If an
/// item switches between inlined and not inlined, its users are treated as changed as well,
/// since whether it is copied into their CGUs depends on it.
pub(crate) fn place_mono_items_incr<'tcx>(
    tcx: TyCtxt<'tcx>,
    graph: &mut MonoGraph<'tcx>,
    edges_changed: &FxHashSet<u32>,
) -> bool {
    let _prof_timer = tcx.prof.generic_activity("mono_graph_place_items");
    let n = graph.items.len();
    const NONE: u32 = u32::MAX;

    // The used-mode slot of each node.
    let mut used_slot = vec![NONE; n];
    for (i, slot) in graph.slots.iter().enumerate() {
        if slot.mode == CollectionMode::UsedItems {
            used_slot[slot.node as usize] = i as u32;
        }
    }

    let mut info = std::mem::take(&mut graph.info);
    info.resize(n, None);
    // Nodes that are no longer used count as changed.
    let mut changed: Vec<bool> =
        (0..n).map(|i| used_slot[i] == NONE && info[i].is_some()).collect();
    let mut inlined_flipped: FxHashSet<u32> = FxHashSet::default();
    let (mut reused, mut computed) = (0usize, 0usize);
    let mut info_changed = false;
    for &u in &graph.used {
        let prev_info = info[u as usize];
        if prev_info.is_some() {
            let dep_node = DepNode {
                kind: DepKind::mono_item_placement_info,
                key_fingerprint: graph.items.key(u).into(),
            };
            if let Some((_, index)) = tcx.dep_graph.try_mark_green(tcx, &dep_node) {
                tcx.dep_graph.read_index(index);
                reused += 1;
                changed[u as usize] = edges_changed.contains(&u);
                continue;
            }
        }
        computed += 1;
        let new = tcx.mono_item_placement_info(graph.items.get(u));
        info_changed |= prev_info != Some(new);
        info[u as usize] = Some(new);
        changed[u as usize] = match prev_info {
            None => true,
            Some(prev) => {
                if prev.inlined != new.inlined {
                    inlined_flipped.insert(u);
                }
                prev != new || edges_changed.contains(&u)
            }
        };
    }

    // Users of items that switched between inlined and not inlined.
    if !inlined_flipped.is_empty() {
        for slot in &graph.slots {
            if slot.mode == CollectionMode::UsedItems
                && slot.used.iter().any(|u| inlined_flipped.contains(u))
            {
                changed[slot.node as usize] = true;
            }
        }
    }

    // CGUs that have to be rebuilt: those with a changed member or a changed root.
    let mut dirty: FxHashSet<Symbol> = FxHashSet::default();
    for (i, _) in changed.iter().enumerate().filter(|&(_, &c)| c) {
        if used_slot[i] == NONE {
            info[i] = None;
        } else if let Some(name) = info[i].unwrap().cgu_name {
            dirty.insert(name);
        }
    }
    let mut reused_cgus = std::mem::take(&mut graph.cgus);
    let prev_cgus = reused_cgus.len();
    reused_cgus.retain(|(name, members)| {
        if !members.is_empty() && !members.iter().any(|&m| changed[m as usize]) {
            return !dirty.contains(name);
        }
        dirty.insert(*name);
        false
    });
    let cgus_changed = !dirty.is_empty() || prev_cgus != reused_cgus.len();

    // Rebuild the dirty CGUs exactly as `place_mono_items` does: roots in collector order,
    // each followed by the inlined items reachable from it (depth first, pre-order).
    let mut built: FxIndexMap<Symbol, FxIndexSet<u32>> = FxIndexMap::default();
    let mut visited: FxIndexSet<u32> = FxIndexSet::default();
    let mut stack: Vec<(u32, usize)> = Vec::new();
    for &u in &graph.used {
        let i = info[u as usize].unwrap();
        if i.inlined {
            continue;
        }
        let name = i.cgu_name.unwrap();
        if !dirty.contains(&name) {
            continue;
        }
        visited.clear();
        stack.push((u, 0));
        while let Some(&mut (node, ref mut pos)) = stack.last_mut() {
            let edges = &graph.slots[used_slot[node as usize] as usize].used;
            if *pos == edges.len() {
                stack.pop();
                continue;
            }
            let target = edges[*pos];
            *pos += 1;
            if info[target as usize].unwrap().inlined && visited.insert(target) {
                stack.push((target, 0));
            }
        }
        let cgu = built.entry(name).or_default();
        cgu.insert(u);
        cgu.extend(visited.iter().copied());
    }

    let mut cgus = reused_cgus;
    let rebuilt = built.len();
    cgus.extend(built.into_iter().map(|(name, items)| (name, items.into_iter().collect())));
    if cgus.is_empty() {
        cgus.push((fallback_cgu_name(tcx), Vec::new()));
    }
    cgus.sort_unstable_by(|a, b| a.0.as_str().cmp(b.0.as_str()));

    if rustc_data_structures::incr_experiments::stats() {
        eprintln!(
            "mono graph: placement info reused for {reused} items, computed for {computed}; \
             {} items changed; {rebuilt} of {} CGUs rebuilt",
            changed.iter().filter(|&&c| c).count(),
            cgus.len()
        );
    }

    graph.info = info;
    graph.cgus = cgus;
    info_changed || cgus_changed
}

fn place_mono_items<'tcx>(
    cx: &PartitioningCx<'_, 'tcx>,
    mono_items: &[MonoItem<'tcx>],
) -> PlacedMonoItems<'tcx> {
    let mut codegen_units = UnordMap::default();
    let is_incremental_build = cx.tcx.sess.opts.incremental.is_some();
    let mut internalization_candidates = UnordSet::default();

    // Determine if monomorphizations instantiated in this crate will be made
    // available to downstream crates. This depends on whether we are in
    // share-generics mode and whether the current crate can even have
    // downstream crates.
    let can_export_generics = cx.tcx.local_crate_exports_generics();
    let always_export_generics = can_export_generics && cx.tcx.sess.opts.share_generics();

    let cgu_name_cache = &mut UnordMap::default();

    let fallback_cgu_name = fallback_cgu_name(cx.tcx);

    for &mono_item in mono_items {
        // Handle only root (GloballyShared) items directly here. Inlined (LocalCopy) items
        // are handled at the bottom of the loop based on reachability, with one exception.
        // The #[lang = "start"] item is the program entrypoint, so there are no calls to it in MIR.
        // So even if its mode is LocalCopy, we need to treat it like a root.
        match mono_item.instantiation_mode(cx.tcx) {
            InstantiationMode::GloballyShared { .. } => {}
            InstantiationMode::LocalCopy => continue,
        }

        let characteristic_def_id = characteristic_def_id_of_mono_item(cx.tcx, mono_item);
        let is_volatile = is_incremental_build && mono_item.is_generic_fn();

        let cgu_name = match characteristic_def_id {
            Some(def_id) => compute_codegen_unit_name(cx.tcx, def_id, is_volatile, cgu_name_cache),
            None => fallback_cgu_name,
        };

        let cgu = codegen_units.entry(cgu_name).or_insert_with(|| CodegenUnit::new(cgu_name));

        let mut can_be_internalized = true;
        let (linkage, visibility) = mono_item_linkage_and_visibility(
            cx.tcx,
            &mono_item,
            &mut can_be_internalized,
            can_export_generics,
            always_export_generics,
        );

        if visibility == Visibility::Hidden && can_be_internalized {
            internalization_candidates.insert(mono_item);
        }
        let size_estimate = mono_item.size_estimate(cx.tcx);

        cgu.items_mut().insert(
            mono_item,
            MonoItemData { inlined: false, linkage, visibility, size_estimate, symbol_hash: 0 },
        );

        // Get all inlined items that are reachable from `mono_item` without
        // going via another root item. This includes drop-glue, functions from
        // external crates, and local functions the definition of which is
        // marked with `#[inline]`.
        let mut reachable_inlined_items = FxIndexSet::default();
        get_reachable_inlined_items(cx.tcx, mono_item, cx.usage_map, &mut reachable_inlined_items);

        // Add those inlined items. It's possible an inlined item is reachable
        // from multiple root items within a CGU, which is fine, it just means
        // the `insert` will be a no-op.
        for inlined_item in reachable_inlined_items {
            // This is a CGU-private copy.
            cgu.items_mut().entry(inlined_item).or_insert_with(|| MonoItemData {
                inlined: true,
                linkage: Linkage::Internal,
                visibility: Visibility::Default,
                size_estimate: inlined_item.size_estimate(cx.tcx),
                symbol_hash: 0,
            });
        }
    }

    // Always ensure we have at least one CGU; otherwise, if we have a
    // crate with just types (for example), we could wind up with no CGU.
    if codegen_units.is_empty() {
        codegen_units.insert(fallback_cgu_name, CodegenUnit::new(fallback_cgu_name));
    }

    let mut codegen_units: Vec<_> = cx.tcx.with_stable_hashing_context(|mut hcx| {
        codegen_units.into_items().map(|(_, cgu)| cgu).collect_sorted(&mut hcx, true)
    });

    for cgu in codegen_units.iter_mut() {
        cgu.compute_size_estimate();
    }

    return PlacedMonoItems { codegen_units, internalization_candidates };

    fn get_reachable_inlined_items<'tcx>(
        tcx: TyCtxt<'tcx>,
        item: MonoItem<'tcx>,
        usage_map: &UsageMap<'tcx>,
        visited: &mut FxIndexSet<MonoItem<'tcx>>,
    ) {
        usage_map.for_each_inlined_used_item(tcx, item, |inlined_item| {
            let is_new = visited.insert(inlined_item);
            if is_new {
                get_reachable_inlined_items(tcx, inlined_item, usage_map, visited);
            }
        });
    }
}

// This function requires the CGUs to be sorted by name on input, and ensures
// they are sorted by name on return, for deterministic behaviour.
fn merge_codegen_units<'tcx>(
    cx: &PartitioningCx<'_, 'tcx>,
    codegen_units: &mut Vec<CodegenUnit<'tcx>>,
) {
    assert!(cx.tcx.sess.codegen_units().as_usize() >= 1);

    // A sorted order here ensures merging is deterministic.
    assert!(codegen_units.is_sorted_by(|a, b| a.name().as_str() <= b.name().as_str()));

    // This map keeps track of what got merged into what.
    let mut cgu_contents: UnordMap<Symbol, Vec<Symbol>> =
        codegen_units.iter().map(|cgu| (cgu.name(), vec![cgu.name()])).collect();

    // If N is the maximum number of CGUs, and the CGUs are sorted from largest
    // to smallest, we repeatedly find which CGU in codegen_units[N..] has the
    // greatest overlap of inlined items with codegen_units[N-1], merge that
    // CGU into codegen_units[N-1], then re-sort by size and repeat.
    //
    // We use inlined item overlap to guide this merging because it minimizes
    // duplication of inlined items, which makes LLVM be faster and generate
    // better and smaller machine code.
    //
    // Why merge into codegen_units[N-1]? We want CGUs to have similar sizes,
    // which means we don't want codegen_units[0..N] (the already big ones)
    // getting any bigger, if we can avoid it. When we have more than N CGUs
    // then at least one of the biggest N will have to grow. codegen_units[N-1]
    // is the smallest of those, and so has the most room to grow.
    let max_codegen_units = cx.tcx.sess.codegen_units().as_usize();
    while codegen_units.len() > max_codegen_units {
        // Sort small CGUs to the back.
        codegen_units.sort_by_key(|cgu| cmp::Reverse(cgu.size_estimate()));

        let cgu_dst = &codegen_units[max_codegen_units - 1];

        // Find the CGU that overlaps the most with `cgu_dst`. In the case of a
        // tie, favour the earlier (bigger) CGU.
        let mut max_overlap = 0;
        let mut max_overlap_i = max_codegen_units;
        for (i, cgu_src) in codegen_units.iter().enumerate().skip(max_codegen_units) {
            if cgu_src.size_estimate() <= max_overlap {
                // None of the remaining overlaps can exceed `max_overlap`, so
                // stop looking.
                break;
            }

            let overlap = compute_inlined_overlap(cgu_dst, cgu_src);
            if overlap > max_overlap {
                max_overlap = overlap;
                max_overlap_i = i;
            }
        }

        let mut cgu_src = codegen_units.swap_remove(max_overlap_i);
        let cgu_dst = &mut codegen_units[max_codegen_units - 1];

        // Move the items from `cgu_src` to `cgu_dst`. Some of them may be
        // duplicate inlined items, in which case the destination CGU is
        // unaffected. Recalculate size estimates afterwards.
        cgu_dst.items_mut().append(cgu_src.items_mut());
        cgu_dst.compute_size_estimate();

        // Record that `cgu_dst` now contains all the stuff that was in
        // `cgu_src` before.
        let mut consumed_cgu_names = cgu_contents.remove(&cgu_src.name()).unwrap();
        cgu_contents.get_mut(&cgu_dst.name()).unwrap().append(&mut consumed_cgu_names);
    }

    // Having multiple CGUs can drastically speed up compilation. But for
    // non-incremental builds, tiny CGUs slow down compilation *and* result in
    // worse generated code. So we don't allow CGUs smaller than this (unless
    // there is just one CGU, of course). Note that CGU sizes of 100,000+ are
    // common in larger programs, so this isn't all that large.
    const NON_INCR_MIN_CGU_SIZE: usize = 1800;

    // Repeatedly merge the two smallest codegen units as long as: it's a
    // non-incremental build, and the user didn't specify a CGU count, and
    // there are multiple CGUs, and some are below the minimum size.
    //
    // The "didn't specify a CGU count" condition is because when an explicit
    // count is requested we observe it as closely as possible. For example,
    // the `compiler_builtins` crate sets `codegen-units = 10000` and it's
    // critical they aren't merged. Also, some tests use explicit small values
    // and likewise won't work if small CGUs are merged.
    while cx.tcx.sess.opts.incremental.is_none()
        && matches!(cx.tcx.sess.codegen_units(), CodegenUnits::Default(_))
        && codegen_units.len() > 1
        && codegen_units.iter().any(|cgu| cgu.size_estimate() < NON_INCR_MIN_CGU_SIZE)
    {
        // Sort small cgus to the back.
        codegen_units.sort_by_key(|cgu| cmp::Reverse(cgu.size_estimate()));

        let mut smallest = codegen_units.pop().unwrap();
        let second_smallest = codegen_units.last_mut().unwrap();

        // Move the items from `smallest` to `second_smallest`. Some of them
        // may be duplicate inlined items, in which case the destination CGU is
        // unaffected. Recalculate size estimates afterwards.
        second_smallest.items_mut().append(smallest.items_mut());
        second_smallest.compute_size_estimate();

        // Don't update `cgu_contents`, that's only for incremental builds.
    }

    name_merged_codegen_units(cx.tcx, codegen_units, cgu_contents);
}

/// `cgu_contents` has the names of the CGUs that each CGU was merged from.
fn name_merged_codegen_units<'tcx>(
    tcx: TyCtxt<'tcx>,
    codegen_units: &mut Vec<CodegenUnit<'tcx>>,
    cgu_contents: UnordMap<Symbol, Vec<Symbol>>,
) {
    // Rename the newly merged CGUs.
    if tcx.sess.opts.incremental.is_some() {
        // If we are doing incremental compilation, we want CGU names to
        // reflect the path of the source level module they correspond to.
        // For CGUs that contain the code of multiple modules because of the
        // merging done above, we use a concatenation of the names of all
        // contained CGUs.
        let new_cgu_names = UnordMap::from(
            cgu_contents
                .items()
                // This `filter` makes sure we only update the name of CGUs that
                // were actually modified by merging.
                .filter(|(_, cgu_contents)| cgu_contents.len() > 1)
                .map(|(current_cgu_name, cgu_contents)| {
                    let mut cgu_contents: Vec<&str> =
                        cgu_contents.iter().map(|s| s.as_str()).collect();

                    // Sort the names, so things are deterministic and easy to
                    // predict. We are sorting primitive `&str`s here so we can
                    // use unstable sort.
                    cgu_contents.sort_unstable();

                    (*current_cgu_name, cgu_contents.join("--"))
                }),
        );

        for cgu in codegen_units.iter_mut() {
            if let Some(new_cgu_name) = new_cgu_names.get(&cgu.name()) {
                let new_cgu_name = if tcx.sess.opts.unstable_opts.human_readable_cgu_names {
                    Symbol::intern(&CodegenUnit::shorten_name(new_cgu_name))
                } else {
                    // If we don't require CGU names to be human-readable,
                    // we use a fixed length hash of the composite CGU name
                    // instead.
                    Symbol::intern(&CodegenUnit::mangle_name(new_cgu_name))
                };
                cgu.set_name(new_cgu_name);
            }

            // Assign symbol name to each CGU units.
            cgu.set_symbol_name(Symbol::intern(&rustc_symbol_mangling::mangle_cgu(
                tcx,
                LOCAL_CRATE,
                Either::Right(cgu.name().as_str()),
            )));
        }

        // A sorted order here ensures what follows can be deterministic.
        codegen_units.sort_by(|a, b| a.name().as_str().cmp(b.name().as_str()));
    } else {
        // When compiling non-incrementally, we rename the CGUS so they have
        // identical names except for the numeric suffix, something like
        // `regex.f10ba03eb5ec7975-cgu.N`, where `N` varies.
        //
        // It is useful for debugging and profiling purposes if the resulting
        // CGUs are sorted by name *and* reverse sorted by size. (CGU 0 is the
        // biggest, CGU 1 is the second biggest, etc.)
        //
        // So first we reverse sort by size. Then we generate the names with
        // zero-padded suffixes, which means they are automatically sorted by
        // names. The numeric suffix width depends on the number of CGUs, which
        // is always greater than zero:
        // - [1,9]     CGUs: `0`, `1`, `2`, ...
        // - [10,99]   CGUs: `00`, `01`, `02`, ...
        // - [100,999] CGUs: `000`, `001`, `002`, ...
        // - etc.
        //
        // If we didn't zero-pad the sorted-by-name order would be `XYZ-cgu.0`,
        // `XYZ-cgu.1`, `XYZ-cgu.10`, `XYZ-cgu.11`, ..., `XYZ-cgu.2`, etc.
        codegen_units.sort_by_key(|cgu| cmp::Reverse(cgu.size_estimate()));
        let num_digits = codegen_units.len().ilog10() as usize + 1;
        for (index, cgu) in codegen_units.iter_mut().enumerate() {
            // Note: `WorkItem::short_description` depends on this name ending
            // with `-cgu.` followed by a numeric suffix. Please keep it in
            // sync with this code.
            let suffix = format!("{index:0num_digits$}");
            let numbered_codegen_unit_name =
                tcx.build_cgu_name_no_mangle(LOCAL_CRATE, &["cgu"], Some(suffix));
            cgu.set_name(numbered_codegen_unit_name);

            cgu.set_symbol_name(Symbol::intern(&rustc_symbol_mangling::mangle_cgu(
                tcx,
                LOCAL_CRATE,
                Either::Left(index.try_into().unwrap()),
            )));
        }
    }
}

/// Compute the combined size of all inlined items that appear in both `cgu1`
/// and `cgu2`.
fn compute_inlined_overlap<'tcx>(cgu1: &CodegenUnit<'tcx>, cgu2: &CodegenUnit<'tcx>) -> usize {
    // Either order works. We pick the one that involves iterating over fewer
    // items.
    let (src_cgu, dst_cgu) =
        if cgu1.items().len() <= cgu2.items().len() { (cgu1, cgu2) } else { (cgu2, cgu1) };

    let mut overlap = 0;
    for (item, data) in src_cgu.items().iter() {
        if data.inlined && dst_cgu.items().contains_key(item) {
            overlap += data.size_estimate;
        }
    }
    overlap
}

fn internalize_symbols<'tcx>(
    cx: &PartitioningCx<'_, 'tcx>,
    codegen_units: &mut [CodegenUnit<'tcx>],
    internalization_candidates: UnordSet<MonoItem<'tcx>>,
) {
    /// For symbol internalization, we need to know whether a symbol/mono-item
    /// is used from outside the codegen unit it is defined in. This type is
    /// used to keep track of that.
    #[derive(Clone, PartialEq, Eq, Debug)]
    enum MonoItemPlacement {
        SingleCgu(Symbol),
        MultipleCgus,
    }

    let mut mono_item_placements = UnordMap::default();
    let single_codegen_unit = codegen_units.len() == 1;

    if !single_codegen_unit {
        for cgu in codegen_units.iter() {
            for item in cgu.items().keys() {
                // If there is more than one codegen unit, we need to keep track
                // in which codegen units each monomorphization is placed.
                match mono_item_placements.entry(*item) {
                    Entry::Occupied(e) => {
                        let placement = e.into_mut();
                        debug_assert!(match *placement {
                            MonoItemPlacement::SingleCgu(cgu_name) => cgu_name != cgu.name(),
                            MonoItemPlacement::MultipleCgus => true,
                        });
                        *placement = MonoItemPlacement::MultipleCgus;
                    }
                    Entry::Vacant(e) => {
                        e.insert(MonoItemPlacement::SingleCgu(cgu.name()));
                    }
                }
            }
        }
    }

    // For each internalization candidates in each codegen unit, check if it is
    // used from outside its defining codegen unit.
    for cgu in codegen_units {
        let home_cgu = MonoItemPlacement::SingleCgu(cgu.name());

        for (item, data) in cgu.items_mut() {
            if !internalization_candidates.contains(item) {
                // This item is no candidate for internalizing, so skip it.
                continue;
            }

            if !single_codegen_unit {
                debug_assert_eq!(mono_item_placements[item], home_cgu);

                if cx
                    .usage_map
                    .get_user_items(*item)
                    .iter()
                    .filter_map(|user_item| {
                        // Some user mono items might not have been
                        // instantiated. We can safely ignore those.
                        mono_item_placements.get(user_item)
                    })
                    .any(|placement| *placement != home_cgu)
                {
                    // Found a user from another CGU, so skip to the next item
                    // without marking this one as internal.
                    continue;
                }
            }

            // When LTO inlines the caller of a naked function, it will attempt but fail to make the
            // naked function symbol visible. To ensure that LTO works correctly, do not default
            // naked functions to internal linkage and default visibility.
            if let MonoItem::Fn(instance) = item {
                let flags = cx.tcx.codegen_instance_attrs(instance.def).flags;
                if flags.contains(CodegenFnAttrFlags::NAKED) {
                    continue;
                }
            }

            // If we got here, we did not find any uses from other CGUs, so
            // it's fine to make this monomorphization internal.
            data.linkage = Linkage::Internal;
            data.visibility = Visibility::Default;
        }
    }
}

fn mark_code_coverage_dead_code_cgu<'tcx>(codegen_units: &mut [CodegenUnit<'tcx>]) {
    assert!(!codegen_units.is_empty());

    // Find the smallest CGU that has exported symbols and put the dead
    // function stubs in that CGU. We look for exported symbols to increase
    // the likelihood the linker won't throw away the dead functions.
    // FIXME(#92165): In order to truly resolve this, we need to make sure
    // the object file (CGU) containing the dead function stubs is included
    // in the final binary. This will probably require forcing these
    // function symbols to be included via `-u` or `/include` linker args.
    let dead_code_cgu = codegen_units
        .iter_mut()
        .filter(|cgu| cgu.items().iter().any(|(_, data)| data.linkage == Linkage::External))
        .min_by_key(|cgu| cgu.size_estimate());

    // If there are no CGUs that have externally linked items, then we just
    // pick the first CGU as a fallback.
    let dead_code_cgu = if let Some(cgu) = dead_code_cgu { cgu } else { &mut codegen_units[0] };

    dead_code_cgu.make_code_coverage_dead_code_cgu();
}

fn characteristic_def_id_of_mono_item<'tcx>(
    tcx: TyCtxt<'tcx>,
    mono_item: MonoItem<'tcx>,
) -> Option<DefId> {
    match mono_item {
        MonoItem::Fn(instance) => {
            let def_id = match instance.def {
                ty::InstanceKind::Item(def) => def,
                ty::InstanceKind::Shim(ty::ShimKind::DropGlue(_, ty)) => {
                    if let Some(ty) = ty {
                        match ty.kind() {
                            ty::Coroutine(def_id, _) => def_id,
                            _ => return None,
                        }
                    } else {
                        return None;
                    }
                }
                ty::InstanceKind::Intrinsic(..)
                | ty::InstanceKind::LlvmIntrinsic(..)
                | ty::InstanceKind::Virtual(..)
                | ty::InstanceKind::Shim(ty::ShimKind::VTable(..))
                | ty::InstanceKind::Shim(ty::ShimKind::Reify(..))
                | ty::InstanceKind::Shim(ty::ShimKind::FnPtr(..))
                | ty::InstanceKind::Shim(ty::ShimKind::ClosureOnce { .. })
                | ty::InstanceKind::Shim(ty::ShimKind::ConstructCoroutineInClosure { .. })
                | ty::InstanceKind::Shim(ty::ShimKind::Clone(..))
                | ty::InstanceKind::Shim(ty::ShimKind::ThreadLocal(..))
                | ty::InstanceKind::Shim(ty::ShimKind::FnAddrAsPtr(..))
                | ty::InstanceKind::Shim(ty::ShimKind::FnStaticInstance(..))
                | ty::InstanceKind::Shim(ty::ShimKind::FnStaticAsPtr(..))
                | ty::InstanceKind::Shim(ty::ShimKind::FnPtrFromPtr(..))
                | ty::InstanceKind::Shim(ty::ShimKind::FutureDropPoll(..))
                | ty::InstanceKind::Shim(ty::ShimKind::AsyncDropGlue(..))
                | ty::InstanceKind::Shim(ty::ShimKind::AsyncDropGlueCtor(..)) => return None,
            };

            // If this is a method, we want to put it into the same module as
            // its self-type. If the self-type does not provide a characteristic
            // DefId, we use the location of the impl after all.

            let assoc_parent = tcx.assoc_parent(def_id);

            if let Some((_, DefKind::Trait)) = assoc_parent {
                let self_ty = instance.args.type_at(0);
                // This is a default implementation of a trait method.
                return characteristic_def_id_of_type(self_ty).or(Some(def_id));
            }

            if let Some((impl_def_id, DefKind::Impl { of_trait })) = assoc_parent {
                if of_trait
                    && tcx.sess.opts.incremental.is_some()
                    && tcx.is_lang_item(tcx.impl_trait_id(impl_def_id), LangItem::Drop)
                {
                    // Put `Drop::drop` into the same cgu as `drop_glue`
                    // since `drop_glue` is the only thing that can call it.
                    return None;
                }

                // This is a method within an impl, find out what the self-type is:
                let impl_self_ty = tcx.instantiate_and_normalize_erasing_regions(
                    instance.args,
                    ty::TypingEnv::fully_monomorphized(),
                    tcx.type_of(impl_def_id),
                );
                if let Some(def_id) = characteristic_def_id_of_type(impl_self_ty) {
                    return Some(def_id);
                }
            }

            Some(def_id)
        }
        MonoItem::Static(def_id) => Some(def_id),
        MonoItem::GlobalAsm(item_id) => Some(item_id.owner_id.to_def_id()),
    }
}

fn compute_codegen_unit_name(
    tcx: TyCtxt<'_>,
    def_id: DefId,
    volatile: bool,
    cache: &mut CguNameCache,
) -> Symbol {
    // Find the innermost module that is not nested within a function.
    let mut current_def_id = def_id;
    let mut cgu_def_id = None;
    // Walk backwards from the item we want to find the module for.
    loop {
        if current_def_id.is_crate_root() {
            if cgu_def_id.is_none() {
                // If we have not found a module yet, take the crate root.
                cgu_def_id = Some(def_id.krate.as_def_id());
            }
            break;
        } else if tcx.def_kind(current_def_id) == DefKind::Mod {
            if cgu_def_id.is_none() {
                cgu_def_id = Some(current_def_id);
            }
        } else {
            // If we encounter something that is not a module, throw away
            // any module that we've found so far because we now know that
            // it is nested within something else.
            cgu_def_id = None;
        }

        current_def_id = tcx.parent(current_def_id);
    }

    let cgu_def_id = cgu_def_id.unwrap();

    *cache.entry((cgu_def_id, volatile)).or_insert_with(|| {
        let def_path = tcx.def_path(cgu_def_id);

        let components = def_path.data.iter().map(|part| match part.data.name() {
            DefPathDataName::Named(name) => name,
            DefPathDataName::Anon { .. } => unreachable!(),
        });

        let volatile_suffix = volatile.then_some("volatile");

        tcx.build_cgu_name(def_path.krate, components, volatile_suffix)
    })
}

// Anything we can't find a proper codegen unit for goes into this.
fn fallback_cgu_name<'tcx>(name_builder: TyCtxt<'tcx>) -> Symbol {
    name_builder.build_cgu_name(LOCAL_CRATE, &["fallback"], Some("cgu"))
}

fn mono_item_linkage_and_visibility<'tcx>(
    tcx: TyCtxt<'tcx>,
    mono_item: &MonoItem<'tcx>,
    can_be_internalized: &mut bool,
    can_export_generics: bool,
    always_export_generics: bool,
) -> (Linkage, Visibility) {
    if let Some(explicit_linkage) = mono_item.explicit_linkage(tcx) {
        return (explicit_linkage, Visibility::Default);
    }
    let vis = mono_item_visibility(
        tcx,
        mono_item,
        can_be_internalized,
        can_export_generics,
        always_export_generics,
    );
    (Linkage::External, vis)
}

type CguNameCache = UnordMap<(DefId, bool), Symbol>;

fn static_visibility<'tcx>(
    tcx: TyCtxt<'tcx>,
    can_be_internalized: &mut bool,
    def_id: DefId,
) -> Visibility {
    if tcx.is_reachable_non_generic(def_id) {
        *can_be_internalized = false;
        default_visibility(tcx, def_id, false)
    } else {
        if tcx.def_kind(def_id).has_codegen_attrs() {
            // Prevent EII and `rustc_std_internal_symbol` statics being internalized.
            let attrs = tcx.codegen_fn_attrs(def_id);
            if attrs.flags.intersects(
                CodegenFnAttrFlags::RUSTC_STD_INTERNAL_SYMBOL
                    | CodegenFnAttrFlags::EXTERNALLY_IMPLEMENTABLE_ITEM,
            ) {
                *can_be_internalized = false;
            }
        }

        Visibility::Hidden
    }
}

fn mono_item_visibility<'tcx>(
    tcx: TyCtxt<'tcx>,
    mono_item: &MonoItem<'tcx>,
    can_be_internalized: &mut bool,
    can_export_generics: bool,
    always_export_generics: bool,
) -> Visibility {
    let instance = match mono_item {
        // This is pretty complicated; see below.
        MonoItem::Fn(instance) => instance,

        // Misc handling for generics and such, but otherwise:
        MonoItem::Static(def_id) => return static_visibility(tcx, can_be_internalized, *def_id),
        MonoItem::GlobalAsm(item_id) => {
            return static_visibility(tcx, can_be_internalized, item_id.owner_id.to_def_id());
        }
    };

    let def_id = match instance.def {
        InstanceKind::Item(def_id)
        | InstanceKind::Shim(ShimKind::DropGlue(def_id, Some(_)))
        | InstanceKind::Shim(ShimKind::FutureDropPoll(def_id, _, _))
        | InstanceKind::Shim(ShimKind::AsyncDropGlue(def_id, _))
        | InstanceKind::Shim(ShimKind::AsyncDropGlueCtor(def_id, _)) => def_id,

        // We match the visibility of statics here
        InstanceKind::Shim(ShimKind::ThreadLocal(def_id)) => {
            return static_visibility(tcx, can_be_internalized, def_id);
        }

        // These are all compiler glue and such, never exported, always hidden.
        InstanceKind::Shim(ShimKind::VTable(..))
        | InstanceKind::Shim(ShimKind::Reify(..))
        | InstanceKind::Shim(ShimKind::FnPtr(..))
        | InstanceKind::Virtual(..)
        | InstanceKind::Intrinsic(..)
        | InstanceKind::LlvmIntrinsic(..)
        | InstanceKind::Shim(ShimKind::ClosureOnce { .. })
        | InstanceKind::Shim(ShimKind::ConstructCoroutineInClosure { .. })
        | InstanceKind::Shim(ShimKind::DropGlue(..))
        | InstanceKind::Shim(ShimKind::Clone(..))
        | InstanceKind::Shim(ShimKind::FnAddrAsPtr(..))
        | InstanceKind::Shim(ShimKind::FnStaticInstance(..))
        | InstanceKind::Shim(ShimKind::FnStaticAsPtr(..))
        | InstanceKind::Shim(ShimKind::FnPtrFromPtr(..)) => return Visibility::Hidden,
    };

    let attrs = tcx.codegen_fn_attrs(def_id);
    if attrs.flags.intersects(CodegenFnAttrFlags::OFFLOAD_KERNEL) {
        *can_be_internalized = false;
        return default_visibility(
            tcx,
            def_id,
            instance.args.non_erasable_generics().next().is_some(),
        );
    }

    // Both the `start_fn` lang item and `main` itself should not be exported,
    // so we give them with `Hidden` visibility but these symbols are
    // only referenced from the actual `main` symbol which we unfortunately
    // don't know anything about during partitioning/collection. As a result we
    // forcibly keep this symbol out of the `internalization_candidates` set.
    //
    // FIXME: eventually we don't want to always force this symbol to have
    //        hidden visibility, it should indeed be a candidate for
    //        internalization, but we have to understand that it's referenced
    //        from the `main` symbol we'll generate later.
    //
    //        This may be fixable with a new `InstanceKind` perhaps? Unsure!
    if tcx.is_entrypoint(def_id) {
        *can_be_internalized = false;
        return Visibility::Hidden;
    }

    let is_generic = instance.args.non_erasable_generics().next().is_some();

    // Upstream `DefId` instances get different handling than local ones.
    let Some(def_id) = def_id.as_local() else {
        return if is_generic
            && (always_export_generics
                || (can_export_generics
                    && tcx.codegen_fn_attrs(def_id).inline == InlineAttr::Never))
        {
            // If it is an upstream monomorphization and we export generics, we must make
            // it available to downstream crates.
            *can_be_internalized = false;
            default_visibility(tcx, def_id, true)
        } else {
            Visibility::Hidden
        };
    };

    if is_generic {
        if always_export_generics
            || (can_export_generics && tcx.codegen_fn_attrs(def_id).inline == InlineAttr::Never)
        {
            if tcx.is_unreachable_local_definition(def_id) {
                // This instance cannot be used from another crate.
                Visibility::Hidden
            } else {
                // This instance might be useful in a downstream crate.
                *can_be_internalized = false;
                default_visibility(tcx, def_id.to_def_id(), true)
            }
        } else {
            // We are not exporting generics or the definition is not reachable
            // for downstream crates, we can internalize its instantiations.
            Visibility::Hidden
        }
    } else {
        // If this isn't a generic function then we mark this a `Default` if
        // this is a reachable item, meaning that it's a symbol other crates may
        // use when they link to us.
        if tcx.is_reachable_non_generic(def_id.to_def_id()) {
            *can_be_internalized = false;
            debug_assert!(!is_generic);
            return default_visibility(tcx, def_id.to_def_id(), false);
        }

        // If this isn't reachable then we're gonna tag this with `Hidden`
        // visibility. In some situations though we'll want to prevent this
        // symbol from being internalized.
        //
        // There's three categories of items here:
        //
        // * First is weak lang items. These are basically mechanisms for
        //   libcore to forward-reference symbols defined later in crates like
        //   the standard library or `#[panic_handler]` definitions. The
        //   definition of these weak lang items needs to be referenceable by
        //   libcore, so we're no longer a candidate for internalization.
        //   Removal of these functions can't be done by LLVM but rather must be
        //   done by the linker as it's a non-local decision.
        //
        // * Second is "std internal symbols". Currently this is primarily used
        //   for allocator symbols. Allocators are a little weird in their
        //   implementation, but the idea is that the compiler, at the last
        //   minute, defines an allocator with an injected object file. The
        //   `alloc` crate references these symbols (`__rust_alloc`) and the
        //   definition doesn't get hooked up until a linked crate artifact is
        //   generated.
        //
        //   The symbols synthesized by the compiler (`__rust_alloc`) are thin
        //   veneers around the actual implementation, some other symbol which
        //   implements the same ABI. These symbols (things like `__rg_alloc`,
        //   `__rdl_alloc`, `__rde_alloc`, etc), are all tagged with "std
        //   internal symbols".
        //
        //   The std-internal symbols here **should not show up in a dll as an
        //   exported interface**, so they return `false` from
        //   `is_reachable_non_generic` above and we'll give them `Hidden`
        //   visibility below. Like the weak lang items, though, we can't let
        //   LLVM internalize them as this decision is left up to the linker to
        //   omit them, so prevent them from being internalized.
        //
        // * Externally implementable items. They work (in this case) pretty much the same as
        //   RUSTC_STD_INTERNAL_SYMBOL in that their implementation is also chosen later in
        //   the compilation process and we can't let them be internalized and they can't
        //   show up as an external interface.
        let attrs = tcx.codegen_fn_attrs(def_id);
        if attrs.flags.intersects(
            CodegenFnAttrFlags::RUSTC_STD_INTERNAL_SYMBOL
                | CodegenFnAttrFlags::EXTERNALLY_IMPLEMENTABLE_ITEM,
        ) {
            *can_be_internalized = false;
        }

        Visibility::Hidden
    }
}

fn default_visibility(tcx: TyCtxt<'_>, id: DefId, is_generic: bool) -> Visibility {
    // Fast-path to avoid expensive query call below
    if tcx.sess.default_visibility() == SymbolVisibility::Interposable {
        return Visibility::Default;
    }

    let export_level = if is_generic {
        // Generic functions never have export-level C.
        SymbolExportLevel::Rust
    } else {
        match tcx.reachable_non_generics(id.krate).get(&id) {
            Some(SymbolExportInfo { level: SymbolExportLevel::C, .. }) => SymbolExportLevel::C,
            _ => SymbolExportLevel::Rust,
        }
    };

    match export_level {
        // C-export level items remain at `Default` to allow C code to
        // access and interpose them.
        SymbolExportLevel::C => Visibility::Default,

        // For all other symbols, `default_visibility` determines which visibility to use.
        SymbolExportLevel::Rust => tcx.sess.default_visibility().into(),
    }
}

fn debug_dump<'a, 'tcx: 'a>(tcx: TyCtxt<'tcx>, label: &str, cgus: &[CodegenUnit<'tcx>]) {
    let dump = move || {
        use std::fmt::Write;

        let mut num_cgus = 0;
        let mut all_cgu_sizes = Vec::new();

        // Note: every unique root item is placed exactly once, so the number
        // of unique root items always equals the number of placed root items.
        //
        // Also, unreached inlined items won't be counted here. This is fine.

        let mut inlined_items = UnordSet::default();

        let mut root_items = 0;
        let mut unique_inlined_items = 0;
        let mut placed_inlined_items = 0;

        let mut root_size = 0;
        let mut unique_inlined_size = 0;
        let mut placed_inlined_size = 0;

        for cgu in cgus.iter() {
            num_cgus += 1;
            all_cgu_sizes.push(cgu.size_estimate());

            for (item, data) in cgu.items() {
                if !data.inlined {
                    root_items += 1;
                    root_size += data.size_estimate;
                } else {
                    if inlined_items.insert(item) {
                        unique_inlined_items += 1;
                        unique_inlined_size += data.size_estimate;
                    }
                    placed_inlined_items += 1;
                    placed_inlined_size += data.size_estimate;
                }
            }
        }

        all_cgu_sizes.sort_unstable_by_key(|&n| cmp::Reverse(n));

        let unique_items = root_items + unique_inlined_items;
        let placed_items = root_items + placed_inlined_items;
        let items_ratio = placed_items as f64 / unique_items as f64;

        let unique_size = root_size + unique_inlined_size;
        let placed_size = root_size + placed_inlined_size;
        let size_ratio = placed_size as f64 / unique_size as f64;

        let mean_cgu_size = placed_size as f64 / num_cgus as f64;

        assert_eq!(placed_size, all_cgu_sizes.iter().sum::<usize>());

        let s = &mut String::new();
        let _ = writeln!(s, "{label}");
        let _ = writeln!(
            s,
            "- unique items: {unique_items} ({root_items} root + {unique_inlined_items} inlined), \
               unique size: {unique_size} ({root_size} root + {unique_inlined_size} inlined)\n\
             - placed items: {placed_items} ({root_items} root + {placed_inlined_items} inlined), \
               placed size: {placed_size} ({root_size} root + {placed_inlined_size} inlined)\n\
             - placed/unique items ratio: {items_ratio:.2}, \
               placed/unique size ratio: {size_ratio:.2}\n\
             - CGUs: {num_cgus}, mean size: {mean_cgu_size:.1}, sizes: {}",
            list(&all_cgu_sizes),
        );
        let _ = writeln!(s);

        for (i, cgu) in cgus.iter().enumerate() {
            let name = cgu.name();
            let size = cgu.size_estimate();
            let num_items = cgu.items().len();
            let mean_size = size as f64 / num_items as f64;

            let mut placed_item_sizes: Vec<_> =
                cgu.items().values().map(|data| data.size_estimate).collect();
            placed_item_sizes.sort_unstable_by_key(|&n| cmp::Reverse(n));
            let sizes = list(&placed_item_sizes);

            let _ = writeln!(s, "- CGU[{i}]");
            let _ = writeln!(s, "  - {name}, size: {size}");
            let _ =
                writeln!(s, "  - items: {num_items}, mean size: {mean_size:.1}, sizes: {sizes}",);

            for (item, data) in cgu.items_in_deterministic_order(tcx) {
                let linkage = data.linkage;
                let symbol_name = item.symbol_name(tcx).name;
                let symbol_hash_start = symbol_name.rfind('h');
                let symbol_hash = symbol_hash_start.map_or("<no hash>", |i| &symbol_name[i..]);
                let kind = if !data.inlined { "root" } else { "inlined" };
                let size = data.size_estimate;
                let _ = with_no_trimmed_paths!(writeln!(
                    s,
                    "  - {item} [{linkage:?}] [{symbol_hash}] ({kind}, size: {size})"
                ));
            }

            let _ = writeln!(s);
        }

        return std::mem::take(s);

        // Converts a slice to a string, capturing repetitions to save space.
        // E.g. `[4, 4, 4, 3, 2, 1, 1, 1, 1, 1]` -> "[4 (x3), 3, 2, 1 (x5)]".
        fn list(ns: &[usize]) -> String {
            let mut v = Vec::new();
            if ns.is_empty() {
                return "[]".to_string();
            }

            let mut elem = |curr, curr_count| {
                if curr_count == 1 {
                    v.push(format!("{curr}"));
                } else {
                    v.push(format!("{curr} (x{curr_count})"));
                }
            };

            let mut curr = ns[0];
            let mut curr_count = 1;

            for &n in &ns[1..] {
                if n != curr {
                    elem(curr, curr_count);
                    curr = n;
                    curr_count = 1;
                } else {
                    curr_count += 1;
                }
            }
            elem(curr, curr_count);

            format!("[{}]", v.join(", "))
        }
    };

    debug!("{}", dump());
}

#[inline(never)] // give this a place in the profiler
fn assert_symbols_are_distinct<'tcx>(tcx: TyCtxt<'tcx>, mono_items: &[MonoItem<'tcx>]) {
    let _prof_timer = tcx.prof.generic_activity("assert_symbols_are_distinct");

    let mut symbols: Vec<_> =
        par_map(mono_items, |mono_item| (mono_item, mono_item.symbol_name(tcx)));

    symbols.sort_by_key(|sym| sym.1);

    for &[(mono_item1, ref sym1), (mono_item2, ref sym2)] in symbols.array_windows() {
        if sym1 == sym2 {
            let span1 = mono_item1.local_span(tcx);
            let span2 = mono_item2.local_span(tcx);

            // Deterministically select one of the spans for error reporting
            let span = match (span1, span2) {
                (Some(span1), Some(span2)) => {
                    Some(if span1.lo().0 > span2.lo().0 { span1 } else { span2 })
                }
                (span1, span2) => span1.or(span2),
            };

            tcx.dcx().emit_fatal(SymbolAlreadyDefined { span, symbol: sym1.to_string() });
        }
    }
}

/// `-Zincremental-experiment-verify`: checks that incremental partitioning produced exactly the
/// CGUs (names, items, item order and item data) that classic partitioning produces.
fn verify_same_partitioning<'tcx>(cgus: &[CodegenUnit<'tcx>], ref_cgus: &[CodegenUnit<'tcx>]) {
    if cgus.len() != ref_cgus.len() {
        bug!("incremental partitioning: {} vs {} CGUs", cgus.len(), ref_cgus.len());
    }
    for (cgu, ref_cgu) in cgus.iter().zip(ref_cgus) {
        if cgu.name() != ref_cgu.name() {
            bug!("incremental partitioning: CGU {} vs {}", cgu.name(), ref_cgu.name());
        }
        // Classic partitioning does not fill in the symbol hash.
        let clear = |cgu: &CodegenUnit<'tcx>| -> FxIndexMap<MonoItem<'tcx>, MonoItemData> {
            cgu.items()
                .iter()
                .map(|(&item, &data)| (item, MonoItemData { symbol_hash: 0, ..data }))
                .collect()
        };
        // This does not compare the order of the items.
        if clear(cgu) != clear(ref_cgu) {
            bug!(
                "incremental partitioning: items of CGU {} differ ({} vs {} items)",
                cgu.name(),
                cgu.items().len(),
                ref_cgu.items().len()
            );
        }
        if cgu.size_estimate() != ref_cgu.size_estimate() {
            bug!("incremental partitioning: size estimate of CGU {} differs", cgu.name());
        }
    }
    if rustc_data_structures::incr_experiments::stats() {
        eprintln!("mono graph: partitioning verified ({} CGUs)", cgus.len());
    }
}

fn collect_and_partition_mono_items(tcx: TyCtxt<'_>, (): ()) -> MonoItemPartitions<'_> {
    collect_and_partition(tcx, None)
}

fn mono_item_partitions_incr(tcx: TyCtxt<'_>, (): ()) -> MonoItemPartitions<'_> {
    collect_and_partition(tcx, Some(tcx.mono_item_graph(())))
}

fn collect_and_partition<'tcx>(
    tcx: TyCtxt<'tcx>,
    graph: Option<&'tcx MonoGraph<'tcx>>,
) -> MonoItemPartitions<'tcx> {
    let collection_strategy = if tcx.sess.link_dead_code() {
        MonoItemCollectionStrategy::Eager
    } else {
        MonoItemCollectionStrategy::Lazy
    };

    let verify = rustc_data_structures::incr_experiments::verify();
    let (items, usage_map) = if let Some(graph) = graph {
        if verify
            || tcx.sess.target.options.static_initializer_must_be_acyclic
            || tcx.sess.opts.unstable_opts.print_mono_items
        {
            let (items, usage_map) = collector::items_and_usage_map_from_graph(graph);
            if verify {
                let (ref_items, ref_usage_map) =
                    collector::collect_crate_mono_items(tcx, collection_strategy);
                collector::verify_same_collection(
                    tcx,
                    &items,
                    &usage_map,
                    &ref_items,
                    &ref_usage_map,
                );
            }
            (items, usage_map)
        } else {
            // Nothing below needs the items.
            (Vec::new(), UsageMap::new())
        }
    } else {
        collector::collect_crate_mono_items(tcx, collection_strategy)
    };
    // Perform checks that need to operate on the entire mono item graph
    target_specific_checks(tcx, &items, &usage_map);

    // If there was an error during collection (e.g. from one of the constants we evaluated),
    // then we stop here. This way codegen does not have to worry about failing constants.
    // (codegen relies on this and ICEs will happen if this is violated.)
    tcx.dcx().abort_if_errors();

    let (codegen_units, _) = tcx.sess.time("partition_and_assert_distinct_symbols", || {
        par_join(
            || {
                let mut codegen_units = match graph {
                    Some(graph) => {
                        let codegen_units = partition_from_graph(tcx, graph);
                        if verify {
                            verify_same_partitioning(
                                &codegen_units,
                                &partition(tcx, &items, &usage_map),
                            );
                        }
                        codegen_units
                    }
                    None => partition(tcx, &items, &usage_map),
                };
                codegen_units[0].make_primary();
                &*tcx.arena.alloc_from_iter(codegen_units)
            },
            || {
                // Equal hashes mean equal names or a hash collision, so look at the names then.
                let distinct = graph.is_some_and(|graph| {
                    let mut hashes: Vec<u64> = graph
                        .used
                        .iter()
                        .map(|&u| graph.info[u as usize].unwrap().symbol_hash)
                        .collect();
                    hashes.sort_unstable();
                    hashes.array_windows().all(|[a, b]| a != b)
                });
                if let Some(graph) = graph {
                    if !distinct || verify {
                        let items: Vec<_> =
                            graph.used.iter().map(|&u| graph.items.get(u)).collect();
                        assert_symbols_are_distinct(tcx, &items);
                    }
                } else {
                    assert_symbols_are_distinct(tcx, &items);
                }
            },
        )
    });

    if tcx.prof.enabled() {
        // Record CGU size estimates for self-profiling.
        for cgu in codegen_units {
            tcx.prof.artifact_size(
                "codegen_unit_size_estimate",
                cgu.name().as_str(),
                cgu.size_estimate() as u64,
            );
        }
    }

    let mono_items = match graph {
        Some(graph) => {
            CodegenedDefs::Hashes(graph.used.iter().filter_map(|&u| graph.items.def(u)).collect())
        }
        None => {
            let mono_items: DefIdSet = items
                .iter()
                .filter_map(|mono_item| match *mono_item {
                    MonoItem::Fn(ref instance) => Some(instance.def_id()),
                    MonoItem::Static(def_id) => Some(def_id),
                    _ => None,
                })
                .collect();
            CodegenedDefs::DefIds(mono_items)
        }
    };

    // Output monomorphization stats per def_id
    if let SwitchWithOptPath::Enabled(ref path) = tcx.sess.opts.unstable_opts.dump_mono_stats
        && let Err(err) =
            dump_mono_items_stats(tcx, codegen_units, path, tcx.crate_name(LOCAL_CRATE))
    {
        tcx.dcx().emit_fatal(CouldntDumpMonoStats { error: err.to_string() });
    }

    if tcx.sess.opts.unstable_opts.print_mono_items {
        let mut item_to_cgus: UnordMap<_, Vec<_>> = Default::default();

        for cgu in codegen_units {
            for (&mono_item, &data) in cgu.items() {
                item_to_cgus.entry(mono_item).or_default().push((cgu.name(), data.linkage));
            }
        }

        let mut item_keys: Vec<_> = items
            .iter()
            .map(|i| {
                let mut output = with_no_trimmed_paths!(i.to_string());
                output.push_str(" @@");
                let mut empty = Vec::new();
                let cgus = item_to_cgus.get_mut(i).unwrap_or(&mut empty);
                cgus.sort_by_key(|(name, _)| *name);
                cgus.dedup();
                for &(ref cgu_name, linkage) in cgus.iter() {
                    output.push(' ');
                    output.push_str(cgu_name.as_str());

                    let linkage_abbrev = match linkage {
                        Linkage::External => "External",
                        Linkage::AvailableExternally => "Available",
                        Linkage::LinkOnceAny => "OnceAny",
                        Linkage::LinkOnceODR => "OnceODR",
                        Linkage::WeakAny => "WeakAny",
                        Linkage::WeakODR => "WeakODR",
                        Linkage::Internal => "Internal",
                        Linkage::ExternalWeak => "ExternalWeak",
                    };

                    output.push('[');
                    output.push_str(linkage_abbrev);
                    output.push(']');
                }
                output
            })
            .collect();

        item_keys.sort();

        for item in item_keys {
            println!("MONO_ITEM {item}");
        }
    }

    MonoItemPartitions { all_mono_items: tcx.arena.alloc(mono_items), codegen_units }
}

fn exported_generic_keys(tcx: TyCtxt<'_>, (): ()) -> Vec<Fingerprint> {
    // The placement info has the linkage before internalization, the units have the final one.
    let units = tcx.mono_item_partitions().codegen_units;
    let graph = tcx.mono_item_graph(());
    let need_visibility = tcx.sess.target.dynamic_linking && !tcx.sess.target.only_cdylib;
    let mut keys: Vec<Fingerprint> = Vec::new();
    for unit in units {
        let nodes = unit.graph_nodes().expect("the units are made from the graph");
        keys.extend(nodes.iter().filter_map(|&(node, data)| {
            (data.linkage == Linkage::External
                && !(need_visibility && data.visibility == Visibility::Hidden)
                && graph.info[node as usize].unwrap().exportable_generic)
                .then(|| graph.items.key(node))
        }));
    }
    keys.sort_unstable();
    keys
}

/// Outputs stats about instantiation counts and estimated size, per `MonoItem`'s
/// def, to a file in the given output directory.
fn dump_mono_items_stats<'tcx>(
    tcx: TyCtxt<'tcx>,
    codegen_units: &[CodegenUnit<'tcx>],
    output_directory: &Option<PathBuf>,
    crate_name: Symbol,
) -> Result<(), Box<dyn std::error::Error>> {
    let output_directory = if let Some(directory) = output_directory {
        fs::create_dir_all(directory)?;
        directory
    } else {
        Path::new(".")
    };

    let format = tcx.sess.opts.unstable_opts.dump_mono_stats_format;
    let ext = format.extension();
    let filename = format!("{crate_name}.mono_items.{ext}");
    let output_path = output_directory.join(&filename);
    let mut file = File::create_buffered(&output_path)?;

    // Gather instantiated mono items grouped by def_id
    let mut items_per_def_id: FxIndexMap<_, Vec<_>> = Default::default();
    for cgu in codegen_units {
        cgu.items()
            .keys()
            // Avoid variable-sized compiler-generated shims
            .filter(|mono_item| mono_item.is_user_defined())
            .for_each(|mono_item| {
                items_per_def_id.entry(mono_item.def_id()).or_default().push(mono_item);
            });
    }

    #[derive(serde::Serialize)]
    struct MonoItem {
        name: String,
        instantiation_count: usize,
        size_estimate: usize,
        total_estimate: usize,
    }

    // Output stats sorted by total instantiated size, from heaviest to lightest
    let mut stats: Vec<_> = items_per_def_id
        .into_iter()
        .map(|(def_id, items)| {
            let name = with_no_trimmed_paths!(tcx.def_path_str(def_id));
            let instantiation_count = items.len();
            let size_estimate = items[0].size_estimate(tcx);
            let total_estimate = instantiation_count * size_estimate;
            MonoItem { name, instantiation_count, size_estimate, total_estimate }
        })
        .collect();
    stats.sort_unstable_by_key(|item| cmp::Reverse(item.total_estimate));

    if !stats.is_empty() {
        match format {
            DumpMonoStatsFormat::Json => serde_json::to_writer(file, &stats)?,
            DumpMonoStatsFormat::Markdown => {
                writeln!(
                    file,
                    "| Item | Instantiation count | Estimated Cost Per Instantiation | Total Estimated Cost |"
                )?;
                writeln!(file, "| --- | ---: | ---: | ---: |")?;

                for MonoItem { name, instantiation_count, size_estimate, total_estimate } in stats {
                    writeln!(
                        file,
                        "| `{name}` | {instantiation_count} | {size_estimate} | {total_estimate} |"
                    )?;
                }
            }
        }
    }

    Ok(())
}

pub(crate) fn provide(providers: &mut Providers) {
    providers.queries.collect_and_partition_mono_items = collect_and_partition_mono_items;
    providers.queries.mono_item_placement_info = mono_item_placement_info;

    providers.queries.is_codegened_item =
        |tcx, def_id| tcx.mono_item_partitions().all_mono_items.contains(tcx, def_id);

    providers.queries.mono_item_partitions_incr = mono_item_partitions_incr;
    providers.queries.exported_generic_keys = exported_generic_keys;
    providers.queries.max_codegen_units = |tcx, ()| tcx.sess.codegen_units().as_usize();
    providers.queries.codegen_unit_list = |tcx, ()| {
        let units = tcx.mono_item_partitions().codegen_units;
        tcx.arena.alloc_from_iter(units.iter().map(|cgu| (cgu.name(), cgu.size_estimate())))
    };

    providers.queries.codegen_unit = |tcx, name| {
        tcx.mono_item_partitions()
            .codegen_units
            .iter()
            .find(|cgu| cgu.name() == name)
            .unwrap_or_else(|| panic!("failed to find cgu with name {name:?}"))
    };

    providers.queries.size_estimate = |tcx, instance| {
        match instance.def {
            // "Normal" functions size estimate: the number of
            // statements, plus one for the terminator.
            InstanceKind::Item(..)
            | InstanceKind::Shim(ShimKind::DropGlue(..))
            | InstanceKind::Shim(ShimKind::AsyncDropGlueCtor(..)) => {
                let mir = tcx.instance_mir(instance.def);
                mir.basic_blocks
                    .iter()
                    .map(|bb| {
                        bb.statements
                            .iter()
                            .filter_map(|stmt| match stmt.kind {
                                StatementKind::StorageLive(_)
                                | StatementKind::StorageDead(_)
                                | StatementKind::StorageAlloc(_) => None,
                                _ => Some(stmt),
                            })
                            .count()
                            + 1
                    })
                    .sum()
            }
            // Other compiler-generated shims size estimate: 1
            _ => 1,
        }
    };

    collector::provide(providers);
}
