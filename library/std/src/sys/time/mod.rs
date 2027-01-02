cfg_select! {
    target_os = "motor" => {
        mod motor;
        use motor as imp;
    }
    all(target_vendor = "fortanix", target_env = "sgx") => {
        mod sgx;
        use sgx as imp;
    }
    target_os = "solid_asp3" => {
        mod solid;
        use solid as imp;
    }
    target_os = "uefi" => {
        mod uefi;
        use uefi as imp;
    }
    any(
        target_os = "hermit",
        target_os = "teeos",
        target_family = "unix",
        target_os = "wasi",
        target_os = "web"
    ) => {
        mod unix;
        use unix as imp;
    }
    target_os = "qtee" => {
        mod qtee;
        use qtee as imp;
    }
    target_os = "vexos" => {
        mod vexos;
        #[expect(unused)]
        mod unsupported;

        mod imp {
            pub use super::unsupported::{SystemTime, UNIX_EPOCH};
            pub use super::vexos::now;
        }
    }
    target_os = "windows" => {
        mod windows;
        use windows as imp;
    }
    target_os = "xous" => {
        mod xous;
        use xous as imp;
    }
    _ => {
        mod unsupported;
        use unsupported as imp;
    }
}

#[cfg(any(target_family = "unix", target_os = "wasi"))]
#[cfg_attr(not(target_os = "linux"), allow(unused_imports))]
pub(super) use imp::CLOCK_ID;
pub use imp::{SystemTime, UNIX_EPOCH, now};

#[cfg(not(target_os = "windows"))]
pub fn epsilon() -> crate::time::Duration {
    crate::time::Duration::ZERO
}

#[cfg(target_os = "windows")]
pub use imp::epsilon;
