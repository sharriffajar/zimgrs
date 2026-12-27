use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr;

use zimg::*;

#[test]
fn null_pointers_never_crash_or_panic() {
    unsafe {
        zimg_get_api_version(ptr::null_mut(), ptr::null_mut());
        zimg_get_version_info(ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
        zimg_image_format_default(ptr::null_mut(), ZIMG_API_VERSION);
        zimg_graph_builder_params_default(ptr::null_mut(), ZIMG_API_VERSION);
        zimg_filter_graph_free(ptr::null_mut());

        let g = zimg_filter_graph_build(ptr::null(), ptr::null(), ptr::null());
        assert!(g.is_null());

        let mut msg = [0 as c_char; 128];
        let code = zimg_get_last_error(msg.as_mut_ptr(), msg.len());
        assert_eq!(code, ZIMG_ERROR_ILLEGAL_ARGUMENT);
        assert!(!CStr::from_ptr(msg.as_ptr()).to_bytes().is_empty());

        zimg_clear_last_error();
        assert_eq!(zimg_get_last_error(msg.as_mut_ptr(), msg.len()), ZIMG_ERROR_SUCCESS);
        assert_eq!(msg[0], 0);

        let mut tmp_sz = 99usize;
        assert_eq!(
            zimg_filter_graph_get_tmp_size(ptr::null(), &mut tmp_sz),
            ZIMG_ERROR_ILLEGAL_ARGUMENT
        );
        let mut buf_lines = 99 as c_uint;
        assert_eq!(
            zimg_filter_graph_get_input_buffering(ptr::null(), &mut buf_lines),
            ZIMG_ERROR_ILLEGAL_ARGUMENT
        );
        assert_eq!(
            zimg_filter_graph_get_output_buffering(ptr::null(), &mut buf_lines),
            ZIMG_ERROR_ILLEGAL_ARGUMENT
        );
        assert_eq!(
            zimg_filter_graph_process(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null_mut(),
                None,
                ptr::null_mut(),
                None,
                ptr::null_mut(),
            ),
            ZIMG_ERROR_ILLEGAL_ARGUMENT
        );
    }
}

#[test]
fn select_buffer_mask_edge_cases() {
    assert_eq!(zimg_select_buffer_mask(0), 0);
    assert_eq!(zimg_select_buffer_mask(1), 0);
    assert_eq!(zimg_select_buffer_mask(2), 1);
    assert_eq!(zimg_select_buffer_mask(3), 3);
    assert_eq!(zimg_select_buffer_mask(4), 3);
    assert_eq!(zimg_select_buffer_mask(5), 7);
    assert_eq!(zimg_select_buffer_mask(32), ZIMG_BUFFER_MAX);
    assert_eq!(zimg_select_buffer_mask(u32::MAX), ZIMG_BUFFER_MAX);
}

#[test]
fn invalid_formats_fail_cleanly() {
    unsafe {
        let mut fmt = std::mem::zeroed::<zimg_image_format>();
        zimg_image_format_default(&mut fmt, ZIMG_API_VERSION);
        fmt.pixel_type = 0; // BYTE
        fmt.width = 0;
        fmt.height = 16;
        assert!(zimg_filter_graph_build(&fmt, &fmt, ptr::null()).is_null());

        fmt.width = 15; // odd width with 4:2:0 subsampling
        fmt.color_family = 2; // YUV
        fmt.subsample_w = 1;
        fmt.subsample_h = 1;
        assert!(zimg_filter_graph_build(&fmt, &fmt, ptr::null()).is_null());
        assert_eq!(
            zimg_get_last_error(ptr::null_mut(), 0),
            ZIMG_ERROR_ILLEGAL_ARGUMENT
        );
    }
}

#[test]
fn negative_stride_and_callback_abort() {
    unsafe extern "C" fn fail_cb(
        _user: *mut c_void,
        _i: c_uint,
        _left: c_uint,
        _right: c_uint,
    ) -> c_int {
        -1
    }

    unsafe {
        let mut fmt = std::mem::zeroed::<zimg_image_format>();
        zimg_image_format_default(&mut fmt, ZIMG_API_VERSION);
        fmt.width = 4;
        fmt.height = 4;
        fmt.pixel_type = 0; // BYTE
        fmt.color_family = 0; // GREY
        fmt.pixel_range = 1; // FULL

        let graph = zimg_filter_graph_build(&fmt, &fmt, ptr::null());
        assert!(!graph.is_null());

        // Rows 0..4 stored top-to-bottom; pass negative stride starting at last row
        let src_data: [u8; 16] = [
            10, 11, 12, 13, // row 0
            20, 21, 22, 23, // row 1
            30, 31, 32, 33, // row 2
            40, 41, 42, 43, // row 3
        ];
        let mut dst_data = [0u8; 16];

        let mut src_buf = std::mem::zeroed::<zimg_image_buffer_const>();
        src_buf.version = ZIMG_API_VERSION;
        src_buf.plane[0] = zimg_image_buffer_plane_const {
            data: src_data.as_ptr().add(12) as *const c_void,
            stride: -4,
            mask: ZIMG_BUFFER_MAX,
        };

        let mut dst_buf = std::mem::zeroed::<zimg_image_buffer>();
        dst_buf.version = ZIMG_API_VERSION;
        dst_buf.plane[0] = zimg_image_buffer_plane {
            data: dst_data.as_mut_ptr() as *mut c_void,
            stride: 4,
            mask: ZIMG_BUFFER_MAX,
        };

        let rc = zimg_filter_graph_process(
            graph,
            &src_buf,
            &dst_buf,
            ptr::null_mut(),
            None,
            ptr::null_mut(),
            None,
            ptr::null_mut(),
        );
        assert_eq!(rc, ZIMG_ERROR_SUCCESS);
        // Output should be vertically flipped rows
        assert_eq!(&dst_data[0..4], &[40, 41, 42, 43]);
        assert_eq!(&dst_data[4..8], &[30, 31, 32, 33]);
        assert_eq!(&dst_data[8..12], &[20, 21, 22, 23]);
        assert_eq!(&dst_data[12..16], &[10, 11, 12, 13]);

        // Abort via unpack callback
        let rc_abort = zimg_filter_graph_process(
            graph,
            &src_buf,
            &dst_buf,
            ptr::null_mut(),
            Some(fail_cb),
            ptr::null_mut(),
            None,
            ptr::null_mut(),
        );
        assert_eq!(rc_abort, ZIMG_ERROR_USER_CALLBACK_FAILED);

        zimg_filter_graph_free(graph);
    }
}
