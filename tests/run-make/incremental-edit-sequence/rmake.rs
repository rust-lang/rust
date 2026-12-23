//@ needs-target-std
//@ ignore-cross-compile
//@ needs-asm-support
//@ needs-backends: llvm

mod case;
mod difference;
mod edits;
mod features;
mod findings;
mod graph;
mod histories;
mod history;
mod invocation;
mod ledger;
mod model;
mod parse;
mod run;
mod self_test;
mod session;

use std::hash::{BuildHasher, Hasher};
use std::panic;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use run_make_support::libloading::Library;

use crate::case::Case;
use crate::findings::Scope;
use crate::run::{Until, run_case};

pub(crate) const CALL_EXPORTED: &str = "--call-exported";

fn main() {
    let mut arguments = std::env::args_os().skip(1);
    if let (Some(argument), Some(path)) = (arguments.next(), arguments.next())
        && argument == CALL_EXPORTED
    {
        // SAFETY: this is safe because we *just* created this library in the fuzzer.
        let exported = unsafe {
            let library = Library::new(path).unwrap();
            let function = library.get::<extern "C" fn() -> u32>(c"d_exported").unwrap();
            function()
        };
        println!("{exported}");
        return;
    }
    let (scope, run) = match std::env::var("FUZZ_REPLAY") {
        Ok(case) => {
            let case: Case = case.parse().unwrap();
            let replay = || findings::collect(run_case(None, &case, Until::Undone));
            (Scope::Replay, panic::catch_unwind(replay))
        }
        Err(_) => match panic::catch_unwind(run_everything) {
            Ok(()) => (Scope::Everything, Ok(())),
            Err(payload) => (Scope::Interrupted, Err(payload)),
        },
    };
    let report = panic::catch_unwind(|| findings::report(scope));
    for result in [run, report] {
        if let Err(payload) = result {
            panic::resume_unwind(payload);
        }
    }
}

fn run_everything() {
    self_test::witness_self_test();
    histories::run_fixed_histories();

    let seed = match std::env::var("FUZZ_SEED") {
        Ok(seed) => seed.parse().expect("FUZZ_SEED is a number"),
        Err(_) => std::hash::RandomState::new().build_hasher().finish(),
    };
    let count = match std::env::var("FUZZ_HISTORIES") {
        Ok(count) => count.parse().expect("FUZZ_HISTORIES is a number"),
        Err(_) => 6 * workers() as u64,
    };
    eprintln!("set FUZZ_SEED={seed} and FUZZ_HISTORIES={count} to repeat this run");
    let seeds: Vec<u64> = (0..count).map(|index| seed.wrapping_add(index)).collect();
    in_parallel("the random histories", &seeds, |seed| {
        findings::collect(run_case(None, &Case::generate(*seed), Until::Undone));
    });
}

pub(crate) fn workers() -> usize {
    std::thread::available_parallelism().map_or(1, |threads| threads.get().div_ceil(2))
}

pub(crate) fn in_parallel<T: Sync>(name: &str, items: &[T], work: impl Fn(&T) + Sync) {
    let start = Instant::now();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers() {
            scope.spawn(|| {
                while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
                    work(item);
                }
            });
        }
    });
    eprintln!("{name} took {} s", start.elapsed().as_secs());
}
