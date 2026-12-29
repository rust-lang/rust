use rand::{RngCore, SeedableRng};

use crate::hash::{BuildHasher, Hash, Hasher, RandomState};
#[cfg(all(test, windows))]
use crate::mem;
use crate::panic::Location;
use crate::path::{Path, PathBuf};
use crate::{env, fs, thread};

/// Test-only replacement for `rand::thread_rng()`, which is unusable for
/// us, as we want to allow running stdlib tests on tier-3 targets which may
/// not have `getrandom` support.
///
/// Does a bit of a song and dance to ensure that the seed is different on
/// each call (as some tests sadly rely on this), but doesn't try that hard.
///
/// This is duplicated in the `core`, `alloc` test suites (as well as
/// `std`'s integration tests), but figuring out a mechanism to share these
/// seems far more painful than copy-pasting a 7 line function a couple
/// times, given that even under a perma-unstable feature, I don't think we
/// want to expose types from `rand` from `std`.
#[track_caller]
pub(crate) fn test_rng() -> rand_xorshift::XorShiftRng {
    let mut hasher = RandomState::new().build_hasher();
    Location::caller().hash(&mut hasher);
    let hc64 = hasher.finish();
    let seed_vec = hc64.to_le_bytes().into_iter().chain(0u8..8).collect::<Vec<u8>>();
    let seed: [u8; 16] = seed_vec.as_slice().try_into().unwrap();
    SeedableRng::from_seed(seed)
}

pub(crate) struct TempDir(PathBuf);

impl TempDir {
    pub(crate) fn join(&self, path: &str) -> PathBuf {
        let TempDir(ref p) = *self;
        p.join(path)
    }

    pub(crate) fn path(&self) -> &Path {
        let TempDir(ref p) = *self;
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        // Gee, seeing how we're testing the fs module I sure hope that we
        // at least implement this correctly!
        let TempDir(ref p) = *self;
        let result = fs::remove_dir_all(p);
        // Avoid panicking while panicking as this causes the process to
        // immediately abort, without displaying test results.
        if !thread::panicking() {
            result.unwrap();
        }
    }
}

#[track_caller] // for `test_rng`
pub(crate) fn tmpdir() -> TempDir {
    let p = env::temp_dir();
    let mut r = test_rng();
    let ret = p.join(&format!("rust-{}", r.next_u32()));
    fs::create_dir(&ret).unwrap();
    TempDir(ret)
}

/// Returns true if we are currently running on Windows 10 v1709 (RS3) or greater.
#[cfg(all(test, windows))]
#[inline]
pub(crate) fn is_windows_10_v1709_or_greater() -> bool {
    is_windows_version_greater_or_equal(WINDOWS_10_1709)
}

/// Checks if we are running a version of Windows newer than the specified one.
#[cfg(all(test, windows))]
fn is_windows_version_greater_or_equal(osvi: &OSVERSIONINFOEXW) -> bool {
    // SAFETY: this function is always safe to call.
    let condmask = unsafe {
        VerSetConditionMask(
            VerSetConditionMask(
                VerSetConditionMask(
                    VerSetConditionMask(0, VER_MAJORVERSION, VER_GREATER_EQUAL as _),
                    VER_MINORVERSION,
                    VER_GREATER_EQUAL as _,
                ),
                VER_SERVICEPACKMAJOR,
                VER_GREATER_EQUAL as _,
            ),
            VER_BUILDNUMBER,
            VER_GREATER_EQUAL as _,
        )
    };

    // SAFETY: osvi needs to point to a memory region valid for at least
    // dwOSVersionInfoSize bytes, which is the case here.
    (unsafe {
        RtlVerifyVersionInfo(
            osvi,
            VER_MAJORVERSION | VER_MINORVERSION | VER_SERVICEPACKMAJOR | VER_BUILDNUMBER,
            condmask,
        )
    }) == STATUS_SUCCESS
}

// The version struct uses build numbers rather than release names so we need to translate.
// Unfortunately the Windows headers do not contain build numbers but
// there's a nice table on wikipedia: https://en.wikipedia.org/wiki/Windows_10_version_history
#[cfg(all(test, windows))]
const WINDOWS_10_1709: &OSVERSIONINFOEXW = &OSVERSIONINFOEXW::new(10, 0, 16299);
#[cfg(all(test, windows))]
const WINDOWS_10_1803: &OSVERSIONINFOEXW = &OSVERSIONINFOEXW::new(10, 0, 17134);

#[cfg(all(test, windows))]
type NTSTATUS = i32;
#[cfg(all(test, windows))]
const STATUS_SUCCESS: NTSTATUS = 0;

#[cfg(all(test, windows))]
#[expect(non_camel_case_types)]
type VER_FLAGS = u32;
#[cfg(all(test, windows))]
const VER_BUILDNUMBER: VER_FLAGS = 4u32;
#[cfg(all(test, windows))]
const VER_GREATER_EQUAL: VER_FLAGS = 3u32;
#[cfg(all(test, windows))]
const VER_MAJORVERSION: VER_FLAGS = 2u32;
#[cfg(all(test, windows))]
const VER_MINORVERSION: VER_FLAGS = 1u32;
#[cfg(all(test, windows))]
const VER_SERVICEPACKMAJOR: VER_FLAGS = 32u32;

#[cfg(all(test, windows))]
#[expect(non_snake_case)]
#[repr(C)]
#[derive(Clone, Copy)]
struct OSVERSIONINFOEXW {
    pub dwOSVersionInfoSize: u32,
    pub dwMajorVersion: u32,
    pub dwMinorVersion: u32,
    pub dwBuildNumber: u32,
    pub dwPlatformId: u32,
    pub szCSDVersion: [u16; 128],
    pub wServicePackMajor: u16,
    pub wServicePackMinor: u16,
    pub wSuiteMask: u16,
    pub wProductType: u8,
    pub wReserved: u8,
}

#[cfg(all(test, windows))]
impl OSVERSIONINFOEXW {
    const fn new(major: u32, minor: u32, build: u32) -> Self {
        Self {
            dwOSVersionInfoSize: mem::size_of::<OSVERSIONINFOEXW>() as _,
            dwMajorVersion: major,
            dwMinorVersion: minor,
            dwBuildNumber: build,
            // SAFETY: this is a plain old C struct
            ..unsafe { mem::zeroed() }
        }
    }
}

#[cfg(all(test, windows))]
windows_link::link!("ntdll.dll" "system" fn RtlVerifyVersionInfo(versioninfo : *const OSVERSIONINFOEXW, typemask : u32, conditionmask : u64) -> NTSTATUS);
#[cfg(all(test, windows))]
windows_link::link!("kernel32.dll" "system" fn VerSetConditionMask(conditionmask : u64, typemask : VER_FLAGS, condition : u8) -> u64);
