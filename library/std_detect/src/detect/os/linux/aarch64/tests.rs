use core::ffi::CStr;

use super::auxvec::auxv_from_file;
use super::*;

// The baseline hwcaps used in the (artificial) auxv test files.
fn baseline_hwcaps() -> AuxVec {
    AuxVec {
        hwcap: HWCAP_FP
            | HWCAP_ASIMD
            | HWCAP_EVTSTRM
            | HWCAP_AES
            | HWCAP_PMULL
            | HWCAP_SHA1
            | HWCAP_SHA2
            | HWCAP_CRC32
            | HWCAP_ATOMICS
            | HWCAP_FPHP
            | HWCAP_ASIMDHP
            | HWCAP_CPUID
            | HWCAP_ASIMDRDM
            | HWCAP_LRCPC
            | HWCAP_DCPOP
            | HWCAP_ASIMDDP
            | HWCAP_SSBS,
        hwcap2: 0,
    }
}

#[test]
fn linux_empty_hwcap2_aarch64() {
    let file = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/detect/test_data/linux-empty-hwcap2-aarch64.auxv\0"
    );
    println!("file: {file}");
    let file = CStr::from_bytes_with_nul(file.as_bytes()).unwrap();
    let v = auxv_from_file(file).unwrap();
    assert_eq!(v, baseline_hwcaps());
}

#[test]
fn linux_no_hwcap2_aarch64() {
    let file =
        concat!(env!("CARGO_MANIFEST_DIR"), "/src/detect/test_data/linux-no-hwcap2-aarch64.auxv\0");
    println!("file: {file}");
    let file = CStr::from_bytes_with_nul(file.as_bytes()).unwrap();
    let v = auxv_from_file(file).unwrap();
    assert_eq!(v, baseline_hwcaps());
}

#[test]
fn linux_hwcap2_aarch64() {
    let file =
        concat!(env!("CARGO_MANIFEST_DIR"), "/src/detect/test_data/linux-hwcap2-aarch64.auxv\0");
    println!("file: {file}");
    let file = CStr::from_bytes_with_nul(file.as_bytes()).unwrap();
    let v = auxv_from_file(file).unwrap();

    let mut expected = baseline_hwcaps();
    expected.hwcap |= HWCAP_PACA;
    expected.hwcap |= HWCAP_PACG;
    expected.hwcap2 |= HWCAP2_DCPODP;
    expected.hwcap2 |= HWCAP2_FRINT;
    expected.hwcap2 |= HWCAP2_RNG;
    expected.hwcap2 |= HWCAP2_BTI;
    expected.hwcap2 |= HWCAP2_MTE;

    assert_eq!(v, expected);
}
