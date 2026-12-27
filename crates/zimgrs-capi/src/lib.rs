//! Drop-in `libzimg.so.2` C ABI boundary for `zimgrs`.
//!
//! All `unsafe` code in the workspace is strictly isolated in this crate.

use std::ffi::c_uint;

#[no_mangle]
pub extern "C" fn zimg_get_api_version(major: *mut c_uint, minor: *mut c_uint) {
    unsafe {
        if !major.is_null() {
            *major = 2;
        }
        if !minor.is_null() {
            *minor = 4;
        }
    }
}

#[no_mangle]
pub extern "C" fn zimg_get_version_info(
    major: *mut c_uint,
    minor: *mut c_uint,
    micro: *mut c_uint,
) {
    unsafe {
        if !major.is_null() {
            *major = 3;
        }
        if !minor.is_null() {
            *minor = 0;
        }
        if !micro.is_null() {
            *micro = 5;
        }
    }
}
