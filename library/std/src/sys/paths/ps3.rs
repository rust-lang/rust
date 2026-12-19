use crate::io;
use crate::path::PathBuf;

pub fn current_exe() -> io::Result<PathBuf> {
    crate::sys::args::args()
        .next()
        .map(PathBuf::from)
        .ok_or_else(|| io::const_error!(io::ErrorKind::NotFound, "argv[0] is not available"))
}

pub fn temp_dir() -> PathBuf {
    PathBuf::from("/dev_hdd0/tmp")
}
