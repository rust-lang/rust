//! Run-time feature detection on Linux

use alloc::string::String;
use alloc::vec::Vec;

fn read_file(orig_path: &core::ffi::CStr) -> Result<Vec<u8>, String> {
    use alloc::format;

    unsafe {
        let file = libc::open(orig_path.as_ptr(), libc::O_RDONLY);
        if file == -1 {
            return Err(format!("Cannot open file at {}", orig_path.display()));
        }

        let mut data = Vec::new();
        loop {
            data.reserve(4096);
            let spare = data.spare_capacity_mut();
            match libc::read(file, spare.as_mut_ptr() as *mut _, spare.len()) {
                -1 => {
                    libc::close(file);
                    return Err(format!(
                        "Error while reading from file at {}",
                        orig_path.display()
                    ));
                }
                0 => break,
                n => data.set_len(data.len() + n as usize),
            }
        }

        libc::close(file);
        Ok(data)
    }
}

cfg_select! {
    target_arch = "aarch64" => {
        pub mod auxvec;
        pub mod aarch64;
        pub(crate) use self::aarch64::detect_features;
    }
    target_arch = "arm" => {
        pub mod auxvec;
        pub mod arm;
        pub(crate) use self::arm::detect_features;
    }
    any(target_arch = "riscv32", target_arch = "riscv64") => {
        pub mod auxvec;
        pub mod riscv;
        pub(crate) use self::riscv::detect_features;
    }
    any(target_arch = "mips", target_arch = "mips64") => {
        pub mod auxvec;
        pub mod mips;
        pub(crate) use self::mips::detect_features;
    }
    any(target_arch = "powerpc", target_arch = "powerpc64") => {
        pub mod auxvec;
        pub mod powerpc;
        pub(crate) use self::powerpc::detect_features;
    }
    any(target_arch = "loongarch32", target_arch = "loongarch64") => {
        pub mod auxvec;
        pub mod loongarch;
        pub(crate) use self::loongarch::detect_features;
    }
    target_arch = "s390x" => {
        pub mod auxvec;
        pub mod s390x;
        pub(crate) use self::s390x::detect_features;
    }
    any(target_arch = "sparc", target_arch = "sparc64") => {
        pub mod auxvec;
        pub mod sparc;
        pub(crate) use self::sparc::detect_features;
    }
    _ => {
        #[cfg_attr(not(test), expect(dead_code, reason = "tested but unused"))]
        pub mod auxvec;
        use crate::detect::cache;
        /// Performs run-time feature detection.
        pub(crate) fn detect_features() -> cache::Initializer {
            cache::Initializer::default()
        }
    }
}
