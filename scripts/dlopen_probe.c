#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const LOCKED_SYMBOLS[13] = {
    "zimg_get_api_version",
    "zimg_get_version_info",
    "zimg_get_last_error",
    "zimg_clear_last_error",
    "zimg_image_format_default",
    "zimg_graph_builder_params_default",
    "zimg_select_buffer_mask",
    "zimg_filter_graph_build",
    "zimg_filter_graph_get_tmp_size",
    "zimg_filter_graph_get_input_buffering",
    "zimg_filter_graph_get_output_buffering",
    "zimg_filter_graph_process",
    "zimg_filter_graph_free",
};

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "./target/release/libzimg.so";
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
        return 1;
    }

    int missing = 0;
    for (int i = 0; i < 13; ++i) {
        dlerror();
        void *sym = dlsym(handle, LOCKED_SYMBOLS[i]);
        const char *err = dlerror();
        if (!sym || err) {
            fprintf(stderr, "MISSING symbol: %s (%s)\n", LOCKED_SYMBOLS[i], err ? err : "null");
            missing++;
        }
    }

    /* Check /proc/self/maps for forbidden C++ runtime */
    int has_libstdcxx = 0;
    FILE *maps = fopen("/proc/self/maps", "r");
    if (maps) {
        char line[1024];
        while (fgets(line, sizeof(line), maps)) {
            if (strstr(line, "libstdc++.so.6")) {
                has_libstdcxx = 1;
                fprintf(stderr, "FORBIDDEN libstdc++.so.6 mapped: %s", line);
            }
        }
        fclose(maps);
    }

    dlclose(handle);

    if (missing == 0 && !has_libstdcxx) {
        printf("OK: %s exports all 13 locked symbols and has zero libstdc++.so.6\n", path);
        return 0;
    }
    return 1;
}
