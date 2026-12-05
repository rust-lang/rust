pub use super::common::Env;
use crate::collections::HashMap;
use crate::ffi::{CStr, OsStr, OsString};
use crate::sync::atomic::Ordering::{Acquire, Release};
use crate::sync::atomic::{Atomic, AtomicPtr};
use crate::sync::{Mutex, OnceLock};
use crate::{io, ptr};

type EnvStore = Mutex<HashMap<OsString, OsString>>;

static ENVP: Atomic<*mut *const u8> = AtomicPtr::new(ptr::null_mut());
static ENV: OnceLock<EnvStore> = OnceLock::new();

#[allow(dead_code)]
pub(crate) unsafe fn init_envp(envp: *const *const u8) {
    if !envp.is_null() {
        ENVP.store(envp.cast_mut(), Release);
    }
}

fn store() -> &'static EnvStore {
    ENV.get_or_init(|| {
        let mut map = HashMap::new();
        let envp = ENVP.load(Acquire);
        if !envp.is_null() {
            let mut i = 0;
            loop {
                let ptr = unsafe { envp.add(i).read() };
                if ptr.is_null() {
                    break;
                }
                let bytes = unsafe { CStr::from_ptr(ptr.cast()) }.to_bytes();
                if let Some(eq) = bytes.iter().position(|&b| b == b'=') {
                    // SAFETY: PS3 uses byte-backed OsString (sys/os_str/bytes.rs).
                    let key =
                        unsafe { OsString::from_encoded_bytes_unchecked(bytes[..eq].to_vec()) };
                    let val =
                        unsafe { OsString::from_encoded_bytes_unchecked(bytes[eq + 1..].to_vec()) };
                    map.insert(key, val);
                }
                i += 1;
            }
        }
        Mutex::new(map)
    })
}

pub fn env() -> Env {
    let entries = store().lock().unwrap().iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    Env::new(entries)
}

pub fn getenv(k: &OsStr) -> Option<OsString> {
    store().lock().unwrap().get(k).cloned()
}

pub unsafe fn setenv(k: &OsStr, v: &OsStr) -> io::Result<()> {
    store().lock().unwrap().insert(k.to_owned(), v.to_owned());
    Ok(())
}

pub unsafe fn unsetenv(k: &OsStr) -> io::Result<()> {
    store().lock().unwrap().remove(k);
    Ok(())
}
