use std::ops::ControlFlow;

use run_make_support::camino::{Utf8Path, Utf8PathBuf};
use run_make_support::rustc_hash::{FxHashMap, FxHashSet};
use run_make_support::{
    has_extension, has_suffix, rfs, shallow_find_directories, shallow_find_files,
};

use crate::graph::{Build, BuildFailure, crash_summary};
use crate::history::{History, Symptom};
use crate::invocation::Site;
use crate::model::{CacheFile, Crate, Damage, KillPoint};
use crate::run::{Ended, Hit, Kill};

impl History<'_> {
    pub(crate) fn finished_session(&self, krate: Crate) -> Option<Utf8PathBuf> {
        newest_finished(self.sessions(krate))
    }

    pub(crate) fn interrupt(
        &self,
        krate: Crate,
        site: Site,
        point: KillPoint,
    ) -> Result<(), Ended> {
        const ATTEMPTS: usize = 8;
        let cache = self.cache_dir(krate);
        rfs::create_dir_all(&cache);
        let copy = self.root().join("saved-cache");
        rfs::copy_dir_all(&cache, &copy);
        let before = self.sessions(krate);
        let unfinished = || {
            let sessions = self.sessions(krate);
            let mut new = sessions.difference(&before);
            new.find(|dir| dir.as_str().ends_with("-working")).and_then(|dir| point_of(dir))
        };
        let mut kill = Kill::Missed;
        for _ in 0..ATTEMPTS {
            let result = self.command(krate, site).run_until(|| {
                if unfinished() == Some(point) {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            });
            let (crash, process) = match result {
                ControlFlow::Break(process) => {
                    kill = if unfinished() == Some(point) { Kill::Landed } else { Kill::Strayed };
                    let stderr = process.invalid_stderr_utf8();
                    let summary = crash_summary(&stderr);
                    (summary.map(|summary| BuildFailure::Crashed { summary, stderr }), process)
                }
                ControlFlow::Continue(process) => {
                    kill = Kill::Missed;
                    match Build::from_output(&process, &self.lane().dir) {
                        Err(failure @ BuildFailure::Crashed { summary: _, stderr: _ }) => {
                            (Some(failure), process)
                        }
                        Err(BuildFailure::UnexpectedIncrementalState { diagnostics: _ })
                        | Ok(_) => (None, process),
                    }
                }
            };
            if let Some(failure) = crash {
                rfs::remove_dir_all(&copy);
                return Err(self.stop(Symptom {
                    context: Some(format!("before it was killed at {point:?}")),
                    ..failure.symptom(krate, site)
                }));
            }
            match kill {
                Kill::Landed => break,
                Kill::Strayed | Kill::Missed => {
                    rfs::remove_dir_all(&cache);
                    rfs::copy_dir_all(&copy, &cache);
                }
            }
            match process.status().code() {
                Some(1) => break,
                Some(_) | None => {}
            }
        }
        rfs::remove_dir_all(&copy);
        self.log.borrow_mut().kills.push((point, kill));
        Ok(())
    }

    pub(crate) fn damage(&self, krate: Crate, damage: Damage) -> Hit {
        let Some(cache) = self.caches.get(&self.cache_key(krate)) else {
            return Hit::NothingToDamage;
        };
        let sessions = self.sessions(krate).into_iter();
        let Some(session) = newest_finished(sessions.filter(|dir| dir.starts_with(&cache.dir)))
        else {
            return Hit::NothingToDamage;
        };
        let path = match damage {
            Damage::Deleted(file) | Damage::Truncated(file) => {
                Some(session.join(file.name()).into_std_path_buf())
            }
            Damage::DeletedObject => {
                shallow_find_files(&session, |path| has_extension(path, "o")).into_iter().min()
            }
        };
        let Some(path) = path.filter(|path| path.exists()) else {
            return Hit::NothingToDamage;
        };
        let contents = rfs::read(&path);
        rfs::remove_file(&path);
        match damage {
            Damage::Deleted(_) | Damage::DeletedObject => {}
            Damage::Truncated(_) => rfs::write(&path, &contents[..contents.len() / 2]),
        }
        Hit::Damaged
    }

    fn sessions(&self, krate: Crate) -> FxHashSet<Utf8PathBuf> {
        let cache = self.cache_dir(krate);
        if !cache.exists() {
            return FxHashSet::default();
        }
        shallow_find_directories(&cache, |dir| !has_suffix(dir, "-lto"))
            .into_iter()
            .flat_map(|dir| shallow_find_directories(dir, |_| true))
            .map(|dir| Utf8PathBuf::from_path_buf(dir).unwrap())
            .collect()
    }
}

fn newest_finished(sessions: impl IntoIterator<Item = Utf8PathBuf>) -> Option<Utf8PathBuf> {
    sessions
        .into_iter()
        .filter(|dir| dir.as_str().ends_with("-final"))
        .max_by_key(|dir| dir.file_name().map(str::to_owned))
}

pub(crate) fn point_of(session: &Utf8Path) -> Option<KillPoint> {
    let mut sizes = FxHashMap::default();
    for entry in std::fs::read_dir(session).ok()?.flatten() {
        let Ok(metadata) = entry.metadata() else { continue };
        sizes.insert(entry.file_name().to_string_lossy().into_owned(), metadata.len());
    }
    if sizes.keys().any(|name| name.ends_with(".o") || name.ends_with(".pre-lto.bc")) {
        return Some(KillPoint::ObjectSaved);
    }
    if sizes.contains_key("dep-graph.part.bin") || !sizes.contains_key(CacheFile::DepGraph.name()) {
        return Some(KillPoint::SessionCreated);
    }
    match sizes.get(CacheFile::QueryCache.name()) {
        None | Some(0) => Some(KillPoint::GraphSaved),
        Some(_) => Some(KillPoint::QueryCacheSaved),
    }
}
