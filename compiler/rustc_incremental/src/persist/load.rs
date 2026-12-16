//! Code to load the dep-graph from files.

use std::sync::Arc;

use rustc_hashes::Hash64;
use rustc_middle::dep_graph::{
    DepGraph, IncrCompSession, SerializedDepGraph, StoreConfig, WorkProductMap,
};
use rustc_middle::query::on_disk_cache::OnDiskCache;
use rustc_serialize::opaque::{FileEncoder, MemDecoder};
use rustc_serialize::{Decodable, Decoder, Encodable, Encoder};
use rustc_session::config::IncrementalStateAssertion;
use rustc_session::{Session, StableCrateId};
use rustc_span::Symbol;
use tracing::debug;

use super::file_format;
use super::fs::*;
use super::work_product::SerializedWorkProduct;
use crate::diagnostics;
use crate::persist::file_format::{OpenFile, OpenFileError};

/// Load the old dep graph and work product index.
///
/// Returns Err(()) if a file was produced by an incompatible compiler version, didn't
/// exist or for some other reason couldn't be used.
fn load_dep_graph(
    sess: &Session,
    incr_comp_session: &IncrCompSession,
) -> Result<(Arc<SerializedDepGraph>, WorkProductMap), ()> {
    assert!(sess.opts.incremental.is_some());

    let _timer = sess.prof.generic_activity("incr_comp_prepare_load_dep_graph");

    // Calling `sess.incr_comp_session_dir()` will panic if `sess.opts.incremental.is_none()`.
    // Fortunately, we just checked that this isn't the case.
    let Some(path) = old_dep_graph_path(incr_comp_session) else {
        return Err(());
    };
    let expected_hash = sess.opts.dep_tracking_hash(false);

    let prev_work_products = load_work_product_index(sess, incr_comp_session)?;

    let _prof_timer = sess.prof.generic_activity("incr_comp_load_dep_graph");

    match file_format::open_incremental_file(sess, &path) {
        Err(OpenFileError::NotFoundOrHeaderMismatch) => Err(()),
        Err(OpenFileError::IoError { err }) => {
            sess.dcx().emit_warn(diagnostics::LoadDepGraph { path, err });
            Err(())
        }
        Ok(OpenFile { mmap, start_pos }) => {
            let Ok(mut decoder) = MemDecoder::new(&mmap, start_pos) else {
                sess.dcx().emit_warn(diagnostics::CorruptFile { path: &path });
                return Err(());
            };
            let prev_commandline_args_hash = Hash64::decode(&mut decoder);

            if prev_commandline_args_hash != expected_hash {
                if sess.opts.unstable_opts.incremental_info {
                    eprintln!(
                        "[incremental] completely ignoring cache because of \
                                    differing commandline arguments"
                    );
                }
                // We can't reuse the cache, purge it.
                debug!("load_dep_graph_new: differing commandline arg hashes");

                // No need to do any further work
                return Err(());
            }

            // Experimental: a non-zero id means that this file is only a delta to a base file.
            let base_id = u64::from_le_bytes(decoder.read_raw_bytes(8).try_into().unwrap());
            let prev_graph = if base_id == 0 {
                SerializedDepGraph::decode(&mut decoder, &sess.prof)
            } else {
                let base_path = old_dep_graph_base_path(incr_comp_session).unwrap();
                match SerializedDepGraph::decode_delta(
                    &mut decoder,
                    &base_path,
                    base_id,
                    &sess.prof,
                ) {
                    Ok(graph) => graph,
                    Err(err) => {
                        sess.dcx().emit_warn(diagnostics::LoadDepGraph { path: base_path, err });
                        return Err(());
                    }
                }
            };

            Ok((prev_graph, prev_work_products))
        }
    }
}

/// Attempt to load the work product index from disk
pub fn load_work_product_index(
    sess: &Session,
    incr_comp_session: &IncrCompSession,
) -> Result<WorkProductMap, ()> {
    let mut prev_work_products = WorkProductMap::default();

    let Some(work_products_path) = old_work_products_path(incr_comp_session) else {
        return Err(());
    };

    if let Ok(OpenFile { mmap, start_pos }) =
        file_format::open_incremental_file(sess, &work_products_path)
    {
        // Decode the list of work_products
        let Ok(mut work_product_decoder) = MemDecoder::new(&mmap[..], start_pos) else {
            sess.dcx().emit_warn(diagnostics::CorruptFile { path: &work_products_path });
            return Err(());
        };
        let work_products: Vec<SerializedWorkProduct> =
            Decodable::decode(&mut work_product_decoder);

        for swp in work_products {
            let all_files_exist = swp.work_product.saved_files.items().all(|(_, path)| {
                let exists = in_old_incr_comp_dir_sess(incr_comp_session, path).unwrap().exists();
                if !exists && sess.opts.unstable_opts.incremental_info {
                    eprintln!("incremental: could not find file for work product: {path}",);
                }
                exists
            });

            if all_files_exist {
                debug!("reconcile_work_products: all files for {:?} exist", swp);
                prev_work_products.insert(swp.id, swp.work_product);
            } else {
                debug!("reconcile_work_products: some file for {:?} does not exist", swp);
                return Err(());
            }
        }
    }

    Ok(prev_work_products)
}

/// Attempts to load the query result cache from disk
///
/// If we are not in incremental compilation mode, returns `None`.
/// Otherwise, tries to load the query result cache from disk,
/// creating an empty cache if it could not be loaded.
pub fn load_query_result_cache(sess: &Session, incr_comp_session: &IncrCompSession) -> OnDiskCache {
    let _prof_timer = sess.prof.generic_activity("incr_comp_load_query_result_cache");

    let Some(path) = old_query_cache_path(incr_comp_session) else {
        return OnDiskCache::new_empty();
    };
    match file_format::open_incremental_file(sess, &path) {
        Ok(OpenFile { mmap, start_pos }) => {
            OnDiskCache::new(sess, mmap, start_pos).unwrap_or_else(|()| {
                sess.dcx().emit_warn(diagnostics::CorruptFile { path: &path });
                OnDiskCache::new_empty()
            })
        }
        Err(OpenFileError::NotFoundOrHeaderMismatch | OpenFileError::IoError { .. }) => {
            OnDiskCache::new_empty()
        }
    }
}

/// Emits a fatal error if the assertion in `-Zassert-incr-state` doesn't match
/// the outcome of trying to load previous-session state.
fn maybe_assert_incr_state(sess: &Session, loaded: bool) {
    // Return immediately if there's nothing to assert.
    let Some(assertion) = sess.opts.unstable_opts.assert_incr_state else { return };

    match assertion {
        IncrementalStateAssertion::Loaded => {
            if !loaded {
                sess.dcx().emit_fatal(diagnostics::AssertLoaded);
            }
        }
        IncrementalStateAssertion::NotLoaded => {
            if loaded {
                sess.dcx().emit_fatal(diagnostics::AssertNotLoaded)
            }
        }
    }
}

/// Loads the previous session's dependency graph from disk if possible, and
/// sets up streaming output for the current session's dep graph data into an
/// incremental session directory.
///
/// In non-incremental mode, a dummy dep graph is returned immediately.
pub fn setup_dep_graph(
    sess: &Session,
    crate_name: Symbol,
    stable_crate_id: StableCrateId,
) -> (DepGraph, Option<IncrCompSession>) {
    if sess.opts.incremental.is_none() {
        return (DepGraph::new_disabled(sess), None);
    }

    // `load_dep_graph` can only be called after `prepare_session_directory`.
    let mut incr_comp_session =
        prepare_session_directory(sess, crate_name, stable_crate_id, "main");
    // Try to load the previous session's dep graph and work products.
    let load_result = load_dep_graph(sess, &incr_comp_session);

    // Emit a fatal error if `-Zassert-incr-state` is present and unsatisfied.
    maybe_assert_incr_state(sess, load_result.is_ok());

    let (prev_graph, prev_work_products) = match load_result {
        Ok(prev) => prev,
        Err(()) => {
            invalidate_old_session_dir(sess, &mut incr_comp_session);
            Default::default()
        }
    };

    // Stream the dep-graph to an alternate file, to avoid overwriting anything in case of errors.
    let path_buf = staging_dep_graph_path(&incr_comp_session);

    let mut encoder = FileEncoder::new(&path_buf).unwrap_or_else(|err| {
        // We're in incremental mode but couldn't set up streaming output of the dep graph.
        // Exit immediately instead of continuing in an inconsistent and untested state.
        sess.dcx().emit_fatal(diagnostics::CreateDepGraph { path: &path_buf, err })
    });

    file_format::write_file_header(&mut encoder, sess);

    // First encode the commandline arguments hash
    sess.opts.dep_tracking_hash(false).encode(&mut encoder);

    let store_config = StoreConfig {
        dep_graph_path: dep_graph_path(&incr_comp_session),
        base_path: dep_graph_base_path(&incr_comp_session),
        header_len: encoder.position(),
    };
    let mut base_id = 0;
    if let Some(id) = prev_graph.delta_base_id() {
        let old = old_dep_graph_base_path(&incr_comp_session).unwrap();
        rustc_fs_util::link_or_copy(&old, &store_config.base_path, false).unwrap_or_else(|err| {
            sess.dcx().emit_fatal(diagnostics::CreateDepGraph { path: &old, err })
        });
        base_id = id;
    }
    encoder.emit_raw_bytes(&u64::to_le_bytes(base_id));
    if base_id != 0 {
        encoder.emit_raw_bytes(prev_graph.delta_records());
    }

    (
        DepGraph::new(sess, prev_graph, prev_work_products, encoder, Some(store_config)),
        Some(incr_comp_session),
    )
}
