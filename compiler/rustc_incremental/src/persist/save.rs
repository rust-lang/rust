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

        // Experimental push mode: carry unchanged nodes over before the graph is finished and
        // before green results are promoted.
        sess.time("push_dg_finish", || tcx.dep_graph.push_finish(tcx));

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

                    // For every green dep node that has a disk-cached value from the
                    // previous session, make sure the value is loaded into the memory
                    // cache, so that it will be serialized as part of this session.
                    //
                    // This reads data from the previous session, so it needs to happen
                    // before dropping the mmap.
                    //
                    // FIXME(Zalathar): This step is intended to be cheap, but still does
                    // quite a lot of work, especially in builds with few or no changes.
                    // Can we be smarter about how we identify values that need promotion?
                    // Can we promote values without decoding them into the memory cache?
                    let delta = on_disk_cache::cache_delta_enabled(tcx);
                    if !delta {
                        tcx.dep_graph.exec_cache_promotions(tcx);
                        // Drop the memory map so that we can remove the file and write to it.
                        on_disk_cache.close_serialized_data_mmap();
                    }

                    if let Some(position) = on_disk_cache.append_position(tcx) {
                        let old = old_query_cache_path(incr_comp_session).unwrap();
                        file_format::append_in(
                            sess,
                            old,
                            query_cache_path,
                            "query cache",
                            position,
                            |encoder| on_disk_cache::OnDiskCache::serialize(tcx, encoder, true),
                        );
                        return;
                    }

                    file_format::save_in(sess, query_cache_path, "query cache", |encoder| {
                        tcx.sess.time("incr_comp_serialize_result_cache", || {
                            on_disk_cache::OnDiskCache::serialize(tcx, encoder, false)
                        })
                    });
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
