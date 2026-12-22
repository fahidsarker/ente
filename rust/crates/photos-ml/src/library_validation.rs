//! Whether macOS lets this process load libraries that its own signer did not
//! sign, such as ONNX Runtime.

/// Whether library validation is on for this process: it was signed with the
/// hardened runtime, as released builds are, and without the entitlement that
/// turns library validation off. Builds from source are not affected.
#[cfg(target_os = "macos")]
pub(crate) fn is_enforced() -> bool {
    // An unreadable status is not a reason to refuse: loading the library
    // reports its own error.
    code_signing_status().is_some_and(requires_validation)
}

#[cfg(not(target_os = "macos"))]
pub(crate) const fn is_enforced() -> bool {
    false
}

/// Reads the kernel's flags rather than the signature, so that entitlements
/// are already taken into account.
#[cfg(target_os = "macos")]
const fn requires_validation(status: u32) -> bool {
    // From XNU's `cs_blobs.h`: set for the hardened runtime, and for
    // `codesign --options library`.
    const CS_FORCED_LV: u32 = 0x10;
    const CS_REQUIRE_LV: u32 = 0x2000;
    status & (CS_FORCED_LV | CS_REQUIRE_LV) != 0
}

#[cfg(target_os = "macos")]
#[expect(
    unsafe_code,
    reason = "csops only writes this process's status flags to the u32 it is given"
)]
fn code_signing_status() -> Option<u32> {
    use std::ffi::{c_int, c_uint, c_void};

    const CS_OPS_STATUS: c_uint = 0;

    unsafe extern "C" {
        fn csops(pid: c_int, ops: c_uint, useraddr: *mut c_void, usersize: usize) -> c_int;
    }

    let pid = c_int::try_from(std::process::id()).ok()?;
    let mut status = 0_u32;
    let result = unsafe {
        csops(
            pid,
            CS_OPS_STATUS,
            (&raw mut status).cast(),
            size_of::<u32>(),
        )
    };
    (result == 0).then_some(status)
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn only_enforced_library_validation_counts() {
        // Statuses macOS reports for a program signed in each way.
        for (status, required) in [
            (0x2202_0201, false), // By the linker, as cargo builds are.
            (0x2200_0201, false), // Ad hoc.
            (0x2201_1301, false), // Hardened, library validation disabled.
            (0x2201_1311, true),  // Hardened.
            (0x2200_2201, true),  // `--options library`.
        ] {
            assert_eq!(requires_validation(status), required, "{status:#x}");
        }
    }

    #[test]
    fn a_build_from_source_is_not_affected() {
        assert!(code_signing_status().is_some());
        assert!(!is_enforced());
    }
}
