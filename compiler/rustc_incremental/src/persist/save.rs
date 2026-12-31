use std::fs;

use rustc_data_structures::sync::par_join;
use rustc_middle::dep_graph::{IncrCompSession, WorkProductMap};
use rustc_middle::query::on_disk_cache;
use rustc_middle::ty::TyCtxt;
use rustc_serialize::Encodable as RustcEncodable;
use rustc_serialize::opaque::FileEncoder;
use rustc_session::Session;
use tracing::debug;

use super::fs::*;
use super::work_product::SerializedWorkProduct;
use super::{clean, file_format};
use crate::assert_dep_graph::assert_dep_graph;
use crate::diagnostics;

/// Saves and writes the [`DepGraph`](rustc_middle::dep_graph::DepGraph) to the file system.
///
/// This function saves both the dep-graph and the query result cache,
/// and drops the result cache.
///
/// This function should only run after all queries have completed.
/// Trying to execute a query afterwards would attempt to read the result cache we just dropped.
pub(crate) fn save_dep_graph(tcx: TyCtxt<'_>) {
    debug!("save_dep_graph()");
    tcx.dep_graph.with_ignore(|| {
        let sess = tcx.sess;
        let Some(incr_comp_session) = tcx.incr_comp_session else {
            return;
        };
        // This is going to be deleted in finalize_session_directory, so let's not create it.
        if sess.dcx().has_errors_or_delayed_bugs().is_some() {
            return;
        }

        let query_cache_path = query_cache_path(incr_comp_session);
        let dep_graph_path = dep_graph_path(incr_comp_session);
        let staging_dep_graph_path = staging_dep_graph_path(incr_comp_session);

        sess.time("assert_dep_graph", || assert_dep_graph(tcx));
        sess.time("check_clean", || clean::check_clean_annotations(tcx));

        par_join(
            move || {
                sess.time("incr_comp_persist_dep_graph", || {
                    if let Err(err) = fs::rename(&staging_dep_graph_path, &dep_graph_path) {
                        sess.dcx().emit_err(diagnostics::MoveDepGraph {
                            from: &staging_dep_graph_path,
                            to: &dep_graph_path,
                            err,
                        });
                    }
                });
            },
            move || {
                // We execute this after `incr_comp_persist_dep_graph` for the serial compiler
                // to catch any potential query execution writing to the dep graph.
                sess.time("incr_comp_persist_result_cache", || {
                    // The on-disk cache struct is always present in incremental mode,
                    // even if there was no previous session.
                    let on_disk_cache = tcx.query_system.on_disk_cache.as_ref().unwrap();

                    if on_disk_cache.can_reuse_serialized_data(tcx) {
                        // Fast path: carry forward untouched green query values by copying the
                        // previous session's raw serialized prefix instead of decoding them into
                        // memory and re-encoding them.
                        file_format::save_in(sess, query_cache_path, "query cache", |encoder| {
                            tcx.sess.time("incr_comp_serialize_result_cache", || {
                                on_disk_cache.serialize_reusing_previous(tcx, encoder)
                            })
                        });

                        // Drop the memory map after reading the previous cache prefix, before
                        // `finalize_session_directory` deletes the old session directory.
                        on_disk_cache.close_serialized_data_mmap();
                    } else {
                        // Full compaction path: load every green disk-cached value into memory
                        // before dropping the mmap, then write a freshly compacted cache file.
                        tcx.dep_graph.exec_cache_promotions(tcx);

                        // Drop the memory map so that we can remove the file and write to it.
                        on_disk_cache.close_serialized_data_mmap();

                        file_format::save_in(sess, query_cache_path, "query cache", |encoder| {
                            tcx.sess.time("incr_comp_serialize_result_cache", || {
                                on_disk_cache::OnDiskCache::serialize(tcx, encoder)
                            })
                        });
                    }
                });
            },
        );
    })
}

/// Saves the work product index.
pub(super) fn save_work_product_index(sess: &Session, incr_comp_session: &IncrCompSession) {
    debug!("save_work_product_index()");
    let path = work_products_path(incr_comp_session);
    file_format::save_in(sess, path, "work product index", |mut e| {
        encode_work_product_index(&incr_comp_session.new_work_products, &mut e);
        e.finish()
    });

    // Check that we did not delete one of the current work-products:
    debug_assert!({
        incr_comp_session.new_work_products.items().all(|(_, wp)| {
            wp.saved_files
                .items()
                .all(|(_, path)| in_incr_comp_dir_sess(incr_comp_session, path).exists())
        })
    });
}

fn encode_work_product_index(work_products: &WorkProductMap, encoder: &mut FileEncoder) {
    let serialized_products: Vec<_> = work_products
        .to_sorted_stable_ord()
        .into_iter()
        .map(|(id, work_product)| SerializedWorkProduct {
            id: *id,
            work_product: work_product.clone(),
        })
        .collect();

    serialized_products.encode(encoder)
}
