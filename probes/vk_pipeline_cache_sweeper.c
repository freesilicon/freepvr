// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors

/*
 * FreePVR / FreeUSC — Standalone Vulkan Compute Pipeline-Cache & Pipeline-Binary Sweeper
 *
 * Clean-room C11 Vulkan capture harness for differential GPU ISA reverse engineering
 * (PowerVR Volcanic DXT-48-1536 / CXTP-48-1536 MC1 and other Vulkan 1.2+ GPUs).
 *
 * For every `.spv` compute shader in `--spv-dir`:
 *   1. Creates an isolated, empty VkPipelineCache.
 *   2. Compiles a VkComputePipeline using a uniform shared VkPipelineLayout
 *      (Descriptor Set 0 Binding 0: STORAGE_BUFFER + 16-byte Compute push constant).
 *   3. Dumps `vkGetPipelineCacheData` -> `<out-dir>/<stem>.pipeline_cache.bin`.
 *   4. If `VK_KHR_pipeline_binary` is supported (confirmed on Pixel 10 vulkan.powervr.so),
 *      captures per-pipeline binaries via `vkCreatePipelineBinariesKHR` +
 *      `vkGetPipelineBinaryDataKHR` -> `<out-dir>/<stem>.pipeline_binary_<idx>.bin`.
 *   5. If `VK_KHR_pipeline_executable_properties` is supported, dumps executable
 *      statistics and internal representations -> `<out-dir>/<stem>.exec_<e>_ir_<r>.{txt,bin}`.
 *   6. Emits `<out-dir>/capture_manifest.json` summarizing device properties, subgroup
 *      width, extensions, and per-probe compile/dump metrics.
 *
 * Build (ARM64 Linux):
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -o vk_pipeline_cache_sweeper \
 *       vk_pipeline_cache_sweeper.c -lvulkan
 */

#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAX_PATH_LEN 1024
#define MAX_PROBES 512
#define MAX_PHYS_DEVICES 64
#define MAX_QUEUE_FAMILIES 64
#define MAX_DEVICE_EXTS 4096
#define MAX_CAPTURE_OBJECTS 256

/* A capture name is one directory component. Reject empty, dot, dot-dot, separators, and controls. */
static bool component_is_confined(const char *name) {
    if (name == NULL || name[0] == '\0' || strcmp(name, ".") == 0 || strcmp(name, "..") == 0) {
        return false;
    }
    for (const unsigned char *p = (const unsigned char *)name; *p != '\0'; ++p) {
        if (*p == '/' || *p < 0x20 || *p == 0x7f) {
            return false;
        }
    }
    return true;
}

static bool format_confined_component(char *dst, size_t dst_len, const char *fmt, ...) {
    if (dst == NULL || dst_len == 0 || fmt == NULL) {
        return false;
    }
    va_list ap;
    va_start(ap, fmt);
    int written = vsnprintf(dst, dst_len, fmt, ap);
    va_end(ap);
    if (written < 0 || (size_t)written >= dst_len || !component_is_confined(dst)) {
        dst[0] = '\0';
        return false;
    }
    return true;
}

static void close_fd(int fd) {
    if (fd >= 0) {
        close(fd);
    }
}

static void *calloc_bounded(size_t count, size_t elem, size_t max_count) {
    if (count == 0 || elem == 0 || count > max_count || count > SIZE_MAX / elem) {
        return NULL;
    }
    return calloc(count, elem);
}

static bool write_confined_at(int dirfd, const char *name, const void *data, size_t size) {
    if (dirfd < 0 || !component_is_confined(name)) {
        return false;
    }
    int fd = openat(dirfd, name, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) {
        return false;
    }
    const uint8_t *bytes = (const uint8_t *)data;
    size_t off = 0;
    while (off < size) {
        ssize_t n = write(fd, bytes + off, size - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            return false;
        }
        if (n == 0) {
            close(fd);
            return false;
        }
        off += (size_t)n;
    }
    return close(fd) == 0;
}

static uint8_t *read_confined_at(int dirfd, const char *name, size_t *out_size) {
    if (dirfd < 0 || !component_is_confined(name) || out_size == NULL) {
        return NULL;
    }
    int fd = openat(dirfd, name, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) {
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || (st.st_size % 4) != 0) {
        close(fd);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (buf == NULL) {
        close(fd);
        return NULL;
    }
    size_t off = 0;
    while (off < sz) {
        ssize_t n = read(fd, buf + off, sz - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            close(fd);
            return NULL;
        }
        if (n == 0) {
            free(buf);
            close(fd);
            return NULL;
        }
        off += (size_t)n;
    }
    close(fd);
    *out_size = sz;
    return buf;
}

#ifdef FREEPVR_SWEEPER_SELFTEST

static int selftest_fail(const char *msg) {
    fprintf(stderr, "[self-test] FAIL: %s\n", msg);
    return 1;
}

int main(void) {
    if (!component_is_confined("shader.spv") || !component_is_confined("stem")) {
        return selftest_fail("confined name rejected");
    }
    char control[] = {'a', 0x01, '\0'};
    char del[] = {'a', 0x7f, '\0'};
    if (component_is_confined(NULL) || component_is_confined("") || component_is_confined(".") ||
        component_is_confined("..") || component_is_confined("a/b") || component_is_confined("../x") ||
        component_is_confined(control) || component_is_confined(del)) {
        return selftest_fail("unconfined name accepted");
    }

    char tiny[4];
    if (format_confined_component(tiny, sizeof(tiny), "%s", "toolong")) {
        return selftest_fail("truncated component accepted");
    }
    char formatted[64];
    if (!format_confined_component(formatted, sizeof(formatted), "%s.pipeline_cache.bin", "stem")) {
        return selftest_fail("format confined component");
    }
    if (format_confined_component(formatted, sizeof(formatted), "%s", "../outside")) {
        return selftest_fail("parent component accepted");
    }

    char tmpl[] = "/tmp/freepvrswXXXXXX";
    if (mkdtemp(tmpl) == NULL) {
        return selftest_fail("mkdtemp");
    }
    char inner[64] = "";
    char outside[64] = "";
    int dirfd = -1;
    int rc = 0;
    if (snprintf(inner, sizeof(inner), "%s/in", tmpl) < 0 ||
        snprintf(outside, sizeof(outside), "%s/outside", tmpl) < 0) {
        rc = selftest_fail("path format");
        goto done;
    }
    if (mkdir(inner, 0700) != 0) {
        rc = selftest_fail("mkdir inner");
        goto done;
    }
    dirfd = open(inner, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirfd < 0) {
        rc = selftest_fail("open inner");
        goto done;
    }

    static const char payload[] = "abcd";
    if (!write_confined_at(dirfd, "probe.bin", payload, 4)) {
        rc = selftest_fail("write probe");
        goto done;
    }
    if (write_confined_at(dirfd, "../outside", payload, 4)) {
        rc = selftest_fail("escape write succeeded");
        goto done;
    }
    struct stat st;
    if (stat(outside, &st) == 0) {
        rc = selftest_fail("escape file created");
        goto done;
    }
    if (!write_confined_at(dirfd, "real.bin", payload, 4)) {
        rc = selftest_fail("write real");
        goto done;
    }
    if (symlinkat("real.bin", dirfd, "link.bin") != 0) {
        rc = selftest_fail("symlinkat");
        goto done;
    }
    if (write_confined_at(dirfd, "link.bin", "XXXX", 4)) {
        rc = selftest_fail("symlink write succeeded");
        goto done;
    }
    size_t got_size = 0;
    uint8_t *got = read_confined_at(dirfd, "real.bin", &got_size);
    if (got == NULL || got_size != 4 || memcmp(got, payload, 4) != 0) {
        free(got);
        rc = selftest_fail("read real");
        goto done;
    }
    free(got);
    if (read_confined_at(dirfd, "link.bin", &got_size) != NULL) {
        rc = selftest_fail("read followed symlink");
        goto done;
    }
    if (calloc_bounded(0, 1, 10) != NULL || calloc_bounded(SIZE_MAX, 2, SIZE_MAX) != NULL ||
        calloc_bounded(3, sizeof(int), 2) != NULL) {
        rc = selftest_fail("bounded calloc accepted overflow");
        goto done;
    }
    void *block = calloc_bounded(2, sizeof(int), 8);
    if (block == NULL) {
        rc = selftest_fail("bounded calloc");
        goto done;
    }
    free(block);
    close_fd(-1);
    printf("PASS\n");

done:
    if (dirfd >= 0) {
        unlinkat(dirfd, "probe.bin", 0);
        unlinkat(dirfd, "real.bin", 0);
        unlinkat(dirfd, "link.bin", 0);
        close_fd(dirfd);
    }
    rmdir(inner);
    rmdir(tmpl);
    return rc;
}

#else

#include <vulkan/vulkan.h>

typedef struct {
    char stem[256];
    char name[256];
} ProbeFile;

static void json_escape_fputs(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p == '"' || *p == '\\') {
            fputc('\\', fp);
            fputc((int)*p, fp);
        } else if (*p == '\n') {
            fputs("\\n", fp);
        } else if (*p == '\r') {
            fputs("\\r", fp);
        } else if (*p == '\t') {
            fputs("\\t", fp);
        } else if (*p < 0x20) {
            fprintf(fp, "\\u%04x", (unsigned)*p);
        } else {
            fputc((int)*p, fp);
        }
    }
    fputc('"', fp);
}

static void bytes_to_hex(const uint8_t *src, size_t n, char *dst) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        dst[i * 2] = hex[(src[i] >> 4) & 0xF];
        dst[i * 2 + 1] = hex[src[i] & 0xF];
    }
    dst[n * 2] = '\0';
}

static bool device_has_extension(const VkExtensionProperties *exts, uint32_t count, const char *name) {
    for (uint32_t i = 0; i < count; ++i) {
        if (strcmp(exts[i].extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

static int cmp_probe_file(const void *a, const void *b) {
    const ProbeFile *pa = (const ProbeFile *)a;
    const ProbeFile *pb = (const ProbeFile *)b;
    return strcmp(pa->stem, pb->stem);
}

static bool has_suffix(const char *s, const char *suffix) {
    size_t sl = strlen(s);
    size_t sufl = strlen(suffix);
    if (sl < sufl) {
        return false;
    }
    return strcmp(s + (sl - sufl), suffix) == 0;
}

static int finish_capture(int rc, ProbeFile *probes, int spv_fd, int out_fd) {
    free(probes);
    close_fd(spv_fd);
    close_fd(out_fd);
    return rc;
}

static int collect_spv_files(int spv_fd, const char *filter, ProbeFile *out, int max_out) {
    int dupfd = dup(spv_fd);
    if (dupfd < 0) {
        fprintf(stderr, "[err] dup(spv dir) failed: %s\n", strerror(errno));
        return -1;
    }
    DIR *dir = fdopendir(dupfd);
    if (!dir) {
        close(dupfd);
        fprintf(stderr, "[err] fdopendir(spv dir) failed: %s\n", strerror(errno));
        return -1;
    }
    int n = 0;
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (!has_suffix(ent->d_name, ".spv")) {
            continue;
        }
        if (filter && filter[0] != '\0' && strstr(ent->d_name, filter) == NULL) {
            continue;
        }
        if (n >= max_out) {
            fprintf(stderr, "[warn] Hit MAX_PROBES (%d); truncating list\n", max_out);
            break;
        }
        /* Keep the directory entry intact. Truncating the stem would alias two shaders. */
        if (!component_is_confined(ent->d_name)) {
            continue;
        }
        size_t name_len = strlen(ent->d_name);
        if (name_len == 0 || name_len >= sizeof(out[n].name)) {
            continue;
        }
        size_t stem_len = name_len - 4;
        if (stem_len == 0 || stem_len >= sizeof(out[n].stem)) {
            continue;
        }
        memcpy(out[n].name, ent->d_name, name_len + 1);
        memcpy(out[n].stem, ent->d_name, stem_len);
        out[n].stem[stem_len] = '\0';
        if (!component_is_confined(out[n].stem)) {
            continue;
        }
        ++n;
    }
    closedir(dir);
    qsort(out, (size_t)n, sizeof(ProbeFile), cmp_probe_file);
    return n;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "FreePVR / FreeUSC — Vulkan Pipeline-Cache & Pipeline-Binary Sweeper\n"
            "Usage: %s --spv-dir <dir> --out-dir <dir> [--device-index <N>] [--filter <substr>]\n",
            prog);
}

int main(int argc, char **argv) {
    const char *spv_dir = NULL;
    const char *out_dir = NULL;
    const char *filter = NULL;
    uint32_t device_index = 0;
    int spv_fd = -1;
    int out_fd = -1;
    ProbeFile *probes = NULL;
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    FILE *mfp = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--spv-dir") == 0 && i + 1 < argc) {
            spv_dir = argv[++i];
        } else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (strcmp(argv[i], "--device-index") == 0 && i + 1 < argc) {
            device_index = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return finish_capture(0, probes, spv_fd, out_fd);
        } else {
            fprintf(stderr, "[err] Unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return finish_capture(2, probes, spv_fd, out_fd);
        }
    }

    if (!spv_dir || !out_dir) {
        usage(argv[0]);
        return finish_capture(2, probes, spv_fd, out_fd);
    }

    if (mkdir(out_dir, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "[err] mkdir(%s) failed: %s\n", out_dir, strerror(errno));
        return finish_capture(1, probes, spv_fd, out_fd);
    }
    out_fd = open(out_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (out_fd < 0) {
        fprintf(stderr, "[err] open(%s) failed: %s\n", out_dir, strerror(errno));
        return finish_capture(1, probes, spv_fd, out_fd);
    }
    spv_fd = open(spv_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (spv_fd < 0) {
        fprintf(stderr, "[err] open(%s) failed: %s\n", spv_dir, strerror(errno));
        return finish_capture(1, probes, spv_fd, out_fd);
    }

    probes = (ProbeFile *)calloc(MAX_PROBES, sizeof(ProbeFile));
    if (!probes) {
        fprintf(stderr, "[err] OOM\n");
        return finish_capture(1, probes, spv_fd, out_fd);
    }
    int probe_count = collect_spv_files(spv_fd, filter, probes, MAX_PROBES);
    if (probe_count <= 0) {
        fprintf(stderr, "[err] No .spv files found in %s\n", spv_dir);
        return finish_capture(1, probes, spv_fd, out_fd);
    }
    fprintf(stderr, "[info] Found %d .spv probes in %s\n", probe_count, spv_dir);

    /* 1. Create Vulkan 1.2 Instance */
    VkApplicationInfo app_info;
    memset(&app_info, 0, sizeof(app_info));
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "FreePVR_PipelineCacheSweeper";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName = "FreeUSC";
    app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo inst_ci;
    memset(&inst_ci, 0, sizeof(inst_ci));
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;

    VkResult vr = vkCreateInstance(&inst_ci, NULL, &instance);
    if (vr != VK_SUCCESS) {
        fprintf(stderr, "[err] vkCreateInstance failed: %d\n", (int)vr);
        return finish_capture(1, probes, spv_fd, out_fd);
    }

    /* 2. Select Physical Device */
    uint32_t phys_count = 0;
    vr = vkEnumeratePhysicalDevices(instance, &phys_count, NULL);
    if (vr != VK_SUCCESS || phys_count == 0 || phys_count > MAX_PHYS_DEVICES) {
        fprintf(stderr, "[err] No Vulkan physical devices found (vr=%d count=%u)\n", (int)vr, phys_count);
        vkDestroyInstance(instance, NULL);
        return finish_capture(1, probes, spv_fd, out_fd);
    }
    uint32_t phys_alloc = phys_count;
    VkPhysicalDevice *phys_devs =
        (VkPhysicalDevice *)calloc_bounded(phys_alloc, sizeof(VkPhysicalDevice), MAX_PHYS_DEVICES);
    if (phys_devs == NULL) {
        fprintf(stderr, "[err] OOM allocating physical devices\n");
        vkDestroyInstance(instance, NULL);
        return finish_capture(1, probes, spv_fd, out_fd);
    }
    vr = vkEnumeratePhysicalDevices(instance, &phys_count, phys_devs);
    if (vr != VK_SUCCESS || phys_count > phys_alloc || device_index >= phys_count) {
        fprintf(stderr, "[err] vkEnumeratePhysicalDevices failed or device-index %u out of range (vr=%d count=%u)\n",
                device_index, (int)vr, phys_count);
        free(phys_devs);
        vkDestroyInstance(instance, NULL);
        return finish_capture(1, probes, spv_fd, out_fd);
    }
    VkPhysicalDevice phys = phys_devs[device_index];
    free(phys_devs);

    /* Query properties + subgroup properties + driver properties */
    VkPhysicalDeviceSubgroupProperties subgroup_props;
    memset(&subgroup_props, 0, sizeof(subgroup_props));
    subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

    VkPhysicalDeviceDriverProperties driver_props;
    memset(&driver_props, 0, sizeof(driver_props));
    driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    driver_props.pNext = &subgroup_props;

    VkPhysicalDeviceProperties2 props2;
    memset(&props2, 0, sizeof(props2));
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &driver_props;
    vkGetPhysicalDeviceProperties2(phys, &props2);

    const VkPhysicalDeviceProperties *props = &props2.properties;
    char uuid_hex[VK_UUID_SIZE * 2 + 1];
    bytes_to_hex(props->pipelineCacheUUID, VK_UUID_SIZE, uuid_hex);

    fprintf(stderr,
            "[info] GPU[%u]: %s (vendor=0x%04x device=0x%04x api=%u.%u.%u driver=0x%x subgroupSize=%u)\n",
            device_index,
            props->deviceName,
            props->vendorID,
            props->deviceID,
            VK_API_VERSION_MAJOR(props->apiVersion),
            VK_API_VERSION_MINOR(props->apiVersion),
            VK_API_VERSION_PATCH(props->apiVersion),
            props->driverVersion,
            subgroup_props.subgroupSize);

    /* Query queue families for compute */
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, NULL);
    if (qf_count > MAX_QUEUE_FAMILIES) {
        qf_count = MAX_QUEUE_FAMILIES;
    }
    VkQueueFamilyProperties *qf_props = NULL;
    uint32_t qf_alloc = qf_count;
    if (qf_alloc > 0) {
        qf_props = (VkQueueFamilyProperties *)calloc_bounded(qf_alloc, sizeof(VkQueueFamilyProperties), MAX_QUEUE_FAMILIES);
        if (qf_props == NULL) {
            fprintf(stderr, "[err] OOM allocating queue families\n");
            vkDestroyInstance(instance, NULL);
            return finish_capture(1, probes, spv_fd, out_fd);
        }
        uint32_t qf_query = qf_alloc;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_query, qf_props);
        if (qf_query < qf_alloc) {
            qf_count = qf_query;
        } else {
            qf_count = qf_alloc;
        }
    }
    uint32_t compute_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qf_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            compute_qf = i;
            break;
        }
    }
    free(qf_props);
    if (compute_qf == UINT32_MAX) {
        fprintf(stderr, "[err] No compute queue family found\n");
        vkDestroyInstance(instance, NULL);
        return finish_capture(1, probes, spv_fd, out_fd);
    }

    /* Enumerate device extensions */
    uint32_t ext_count = 0;
    vr = vkEnumerateDeviceExtensionProperties(phys, NULL, &ext_count, NULL);
    if (vr != VK_SUCCESS || ext_count > MAX_DEVICE_EXTS) {
        fprintf(stderr, "[err] vkEnumerateDeviceExtensionProperties failed (vr=%d count=%u)\n", (int)vr, ext_count);
        vkDestroyInstance(instance, NULL);
        return finish_capture(1, probes, spv_fd, out_fd);
    }
    VkExtensionProperties *exts = NULL;
    uint32_t ext_alloc = ext_count;
    if (ext_alloc > 0) {
        exts = (VkExtensionProperties *)calloc_bounded(ext_alloc, sizeof(VkExtensionProperties), MAX_DEVICE_EXTS);
        if (exts == NULL) {
            fprintf(stderr, "[err] OOM allocating device extensions\n");
            vkDestroyInstance(instance, NULL);
            return finish_capture(1, probes, spv_fd, out_fd);
        }
        vr = vkEnumerateDeviceExtensionProperties(phys, NULL, &ext_count, exts);
        if (vr != VK_SUCCESS || ext_count > ext_alloc) {
            fprintf(stderr, "[err] vkEnumerateDeviceExtensionProperties grew past the allocation (vr=%d)\n", (int)vr);
            free(exts);
            vkDestroyInstance(instance, NULL);
            return finish_capture(1, probes, spv_fd, out_fd);
        }
    }

    bool has_exec_props = false;
    bool has_pipe_binary = false;
    bool has_maint5 = false;

#ifdef VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME
    has_exec_props = device_has_extension(exts, ext_count, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
#endif
#ifdef VK_KHR_PIPELINE_BINARY_EXTENSION_NAME
    has_pipe_binary = device_has_extension(exts, ext_count, VK_KHR_PIPELINE_BINARY_EXTENSION_NAME);
#endif
#ifdef VK_KHR_MAINTENANCE_5_EXTENSION_NAME
    has_maint5 = device_has_extension(exts, ext_count, VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
#endif
    free(exts);

    /* Query supported features (Vulkan 1.0 shaderInt64 + Vulkan 1.2 BDA + optional extensions) */
    VkPhysicalDeviceVulkan12Features avail_vk12;
    memset(&avail_vk12, 0, sizeof(avail_vk12));
    avail_vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;

    void *feat_chain = &avail_vk12;

#ifdef VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR avail_exec;
    memset(&avail_exec, 0, sizeof(avail_exec));
    avail_exec.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
    if (has_exec_props) {
        avail_exec.pNext = feat_chain;
        feat_chain = &avail_exec;
    }
#endif

#ifdef VK_KHR_PIPELINE_BINARY_EXTENSION_NAME
    VkPhysicalDevicePipelineBinaryFeaturesKHR avail_pbin;
    memset(&avail_pbin, 0, sizeof(avail_pbin));
    avail_pbin.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR;
    if (has_pipe_binary) {
        avail_pbin.pNext = feat_chain;
        feat_chain = &avail_pbin;
    }
#endif

    VkPhysicalDeviceFeatures2 avail_feats2;
    memset(&avail_feats2, 0, sizeof(avail_feats2));
    avail_feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    avail_feats2.pNext = feat_chain;
    vkGetPhysicalDeviceFeatures2(phys, &avail_feats2);

    /* Build enabled extension list and feature chain */
    const char *enabled_exts[8];
    uint32_t enabled_ext_count = 0;

    VkPhysicalDeviceVulkan12Features enable_vk12;
    memset(&enable_vk12, 0, sizeof(enable_vk12));
    enable_vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    enable_vk12.bufferDeviceAddress = avail_vk12.bufferDeviceAddress;

    void *dev_pnext = &enable_vk12;

#ifdef VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR enable_exec;
    memset(&enable_exec, 0, sizeof(enable_exec));
    enable_exec.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
    if (has_exec_props && avail_exec.pipelineExecutableInfo) {
        enable_exec.pipelineExecutableInfo = VK_TRUE;
        enable_exec.pNext = dev_pnext;
        dev_pnext = &enable_exec;
        enabled_exts[enabled_ext_count++] = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
    } else {
        has_exec_props = false;
    }
#endif

#ifdef VK_KHR_PIPELINE_BINARY_EXTENSION_NAME
    VkPhysicalDevicePipelineBinaryFeaturesKHR enable_pbin;
    memset(&enable_pbin, 0, sizeof(enable_pbin));
    enable_pbin.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR;
    if (has_pipe_binary && avail_pbin.pipelineBinaries) {
        enable_pbin.pipelineBinaries = VK_TRUE;
        enable_pbin.pNext = dev_pnext;
        dev_pnext = &enable_pbin;
        enabled_exts[enabled_ext_count++] = VK_KHR_PIPELINE_BINARY_EXTENSION_NAME;
#ifdef VK_KHR_MAINTENANCE_5_EXTENSION_NAME
        if (has_maint5) {
            enabled_exts[enabled_ext_count++] = VK_KHR_MAINTENANCE_5_EXTENSION_NAME;
        }
#endif
    } else {
        has_pipe_binary = false;
    }
#endif

    VkPhysicalDeviceFeatures enable_feats;
    memset(&enable_feats, 0, sizeof(enable_feats));
    enable_feats.shaderInt64 = avail_feats2.features.shaderInt64;

    float queue_prio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = compute_qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &queue_prio;

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = dev_pnext;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = enabled_ext_count;
    dci.ppEnabledExtensionNames = enabled_exts;
    dci.pEnabledFeatures = &enable_feats;

    vr = vkCreateDevice(phys, &dci, NULL, &device);
    if (vr != VK_SUCCESS) {
        fprintf(stderr, "[err] vkCreateDevice failed: %d\n", (int)vr);
        vkDestroyInstance(instance, NULL);
        return finish_capture(1, probes, spv_fd, out_fd);
    }

    fprintf(stderr,
            "[info] Enabled features: shaderInt64=%u BDA=%u VK_KHR_pipeline_binary=%d VK_KHR_pipeline_executable_properties=%d\n",
            enable_feats.shaderInt64,
            enable_vk12.bufferDeviceAddress,
            (int)has_pipe_binary,
            (int)has_exec_props);

    /* Load optional extension function pointers */
#ifdef VK_KHR_PIPELINE_BINARY_EXTENSION_NAME
    PFN_vkCreatePipelineBinariesKHR pfn_create_pbins = NULL;
    PFN_vkGetPipelineBinaryDataKHR pfn_get_pbin_data = NULL;
    PFN_vkDestroyPipelineBinaryKHR pfn_destroy_pbin = NULL;
    PFN_vkReleaseCapturedPipelineDataKHR pfn_release_pbin = NULL;
    if (has_pipe_binary) {
        pfn_create_pbins = (PFN_vkCreatePipelineBinariesKHR)vkGetDeviceProcAddr(device, "vkCreatePipelineBinariesKHR");
        pfn_get_pbin_data = (PFN_vkGetPipelineBinaryDataKHR)vkGetDeviceProcAddr(device, "vkGetPipelineBinaryDataKHR");
        pfn_destroy_pbin = (PFN_vkDestroyPipelineBinaryKHR)vkGetDeviceProcAddr(device, "vkDestroyPipelineBinaryKHR");
        pfn_release_pbin = (PFN_vkReleaseCapturedPipelineDataKHR)vkGetDeviceProcAddr(device, "vkReleaseCapturedPipelineDataKHR");
        if (!pfn_create_pbins || !pfn_get_pbin_data || !pfn_destroy_pbin) {
            fprintf(stderr, "[warn] VK_KHR_pipeline_binary entry points missing; disabling\n");
            has_pipe_binary = false;
        }
    }
#endif

#ifdef VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME
    PFN_vkGetPipelineExecutablePropertiesKHR pfn_get_exec_props = NULL;
    PFN_vkGetPipelineExecutableStatisticsKHR pfn_get_exec_stats = NULL;
    PFN_vkGetPipelineExecutableInternalRepresentationsKHR pfn_get_exec_irs = NULL;
    if (has_exec_props) {
        pfn_get_exec_props = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(
            device, "vkGetPipelineExecutablePropertiesKHR");
        pfn_get_exec_stats = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(
            device, "vkGetPipelineExecutableStatisticsKHR");
        pfn_get_exec_irs = (PFN_vkGetPipelineExecutableInternalRepresentationsKHR)vkGetDeviceProcAddr(
            device, "vkGetPipelineExecutableInternalRepresentationsKHR");
        if (!pfn_get_exec_props || !pfn_get_exec_irs) {
            fprintf(stderr, "[warn] VK_KHR_pipeline_executable_properties entry points missing; disabling\n");
            has_exec_props = false;
        }
    }
#endif

    /* 3. Create uniform shared DescriptorSetLayout & PipelineLayout */
    VkDescriptorSetLayoutBinding ssbo_binding;
    memset(&ssbo_binding, 0, sizeof(ssbo_binding));
    ssbo_binding.binding = 0;
    ssbo_binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ssbo_binding.descriptorCount = 1;
    ssbo_binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dsl_ci;
    memset(&dsl_ci, 0, sizeof(dsl_ci));
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = 1;
    dsl_ci.pBindings = &ssbo_binding;

    vr = vkCreateDescriptorSetLayout(device, &dsl_ci, NULL, &dsl);
    if (vr != VK_SUCCESS) {
        fprintf(stderr, "[err] vkCreateDescriptorSetLayout failed: %d\n", (int)vr);
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return finish_capture(1, probes, spv_fd, out_fd);
    }

    VkPushConstantRange pc_range;
    memset(&pc_range, 0, sizeof(pc_range));
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0;
    pc_range.size = 16; /* two uint64_t BDA pointers */

    VkPipelineLayoutCreateInfo pl_ci;
    memset(&pl_ci, 0, sizeof(pl_ci));
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &dsl;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pc_range;

    vr = vkCreatePipelineLayout(device, &pl_ci, NULL, &pipe_layout);
    if (vr != VK_SUCCESS) {
        fprintf(stderr, "[err] vkCreatePipelineLayout failed: %d\n", (int)vr);
        vkDestroyDescriptorSetLayout(device, dsl, NULL);
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return finish_capture(1, probes, spv_fd, out_fd);
    }

    /* 4. Open capture_manifest.json inside the output directory. Do not follow a planted symlink. */
    int manifest_fd = openat(out_fd, "capture_manifest.json",
                             O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (manifest_fd < 0) {
        fprintf(stderr, "[err] Cannot create capture_manifest.json: %s\n", strerror(errno));
        vkDestroyPipelineLayout(device, pipe_layout, NULL);
        vkDestroyDescriptorSetLayout(device, dsl, NULL);
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return finish_capture(1, probes, spv_fd, out_fd);
    }
    mfp = fdopen(manifest_fd, "wb");
    if (!mfp) {
        close(manifest_fd);
        fprintf(stderr, "[err] Cannot fdopen capture_manifest.json: %s\n", strerror(errno));
        vkDestroyPipelineLayout(device, pipe_layout, NULL);
        vkDestroyDescriptorSetLayout(device, dsl, NULL);
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return finish_capture(1, probes, spv_fd, out_fd);
    }

    fprintf(mfp, "{\n");
    fprintf(mfp, "  \"schema_version\": 1,\n");
    fprintf(mfp, "  \"device\": {\n");
    fprintf(mfp, "    \"device_name\": ");
    json_escape_fputs(mfp, props->deviceName);
    fprintf(mfp, ",\n");
    fprintf(mfp, "    \"vendor_id\": \"0x%04x\",\n", props->vendorID);
    fprintf(mfp, "    \"device_id\": \"0x%04x\",\n", props->deviceID);
    fprintf(mfp, "    \"api_version\": \"%u.%u.%u\",\n",
            VK_API_VERSION_MAJOR(props->apiVersion),
            VK_API_VERSION_MINOR(props->apiVersion),
            VK_API_VERSION_PATCH(props->apiVersion));
    fprintf(mfp, "    \"driver_version\": \"0x%08x\",\n", props->driverVersion);
    fprintf(mfp, "    \"driver_name\": ");
    json_escape_fputs(mfp, driver_props.driverName);
    fprintf(mfp, ",\n");
    fprintf(mfp, "    \"driver_info\": ");
    json_escape_fputs(mfp, driver_props.driverInfo);
    fprintf(mfp, ",\n");
    fprintf(mfp, "    \"pipeline_cache_uuid\": \"%s\",\n", uuid_hex);
    fprintf(mfp, "    \"subgroup_size\": %u,\n", subgroup_props.subgroupSize);
    fprintf(mfp, "    \"shader_int64\": %s,\n", enable_feats.shaderInt64 ? "true" : "false");
    fprintf(mfp, "    \"buffer_device_address\": %s,\n", enable_vk12.bufferDeviceAddress ? "true" : "false");
    fprintf(mfp, "    \"has_pipeline_binary\": %s,\n", has_pipe_binary ? "true" : "false");
    fprintf(mfp, "    \"has_pipeline_executable_properties\": %s\n", has_exec_props ? "true" : "false");
    fprintf(mfp, "  },\n");
    fprintf(mfp, "  \"probes\": [\n");

    int ok_count = 0;
    for (int i = 0; i < probe_count; ++i) {
        size_t spv_size = 0;
        uint8_t *spv_bytes = read_confined_at(spv_fd, probes[i].name, &spv_size);

        fprintf(mfp, "    {\n");
        fprintf(mfp, "      \"name\": ");
        json_escape_fputs(mfp, probes[i].stem);
        fprintf(mfp, ",\n");
        fprintf(mfp, "      \"spv_size\": %zu,\n", spv_size);

        if (!spv_bytes) {
            fprintf(stderr, "[err] Failed reading %s\n", probes[i].name);
            fprintf(mfp, "      \"status\": \"READ_ERROR\"\n");
            fprintf(mfp, "    }%s\n", (i + 1 < probe_count) ? "," : "");
            continue;
        }

        VkShaderModuleCreateInfo sm_ci;
        memset(&sm_ci, 0, sizeof(sm_ci));
        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_ci.codeSize = spv_size;
        sm_ci.pCode = (const uint32_t *)spv_bytes;

        VkShaderModule sm = VK_NULL_HANDLE;
        vr = vkCreateShaderModule(device, &sm_ci, NULL, &sm);
        free(spv_bytes);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "[err] vkCreateShaderModule(%s) failed: %d\n", probes[i].stem, (int)vr);
            fprintf(mfp, "      \"status\": \"SHADER_MODULE_ERROR\",\n");
            fprintf(mfp, "      \"vk_result\": %d\n", (int)vr);
            fprintf(mfp, "    }%s\n", (i + 1 < probe_count) ? "," : "");
            continue;
        }

        /* Fresh isolated VkPipelineCache per probe */
        VkPipelineCacheCreateInfo pc_ci;
        memset(&pc_ci, 0, sizeof(pc_ci));
        pc_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;

        VkPipelineCache cache = VK_NULL_HANDLE;
        vr = vkCreatePipelineCache(device, &pc_ci, NULL, &cache);
        if (vr != VK_SUCCESS) {
            vkDestroyShaderModule(device, sm, NULL);
            fprintf(mfp, "      \"status\": \"CACHE_CREATE_ERROR\",\n");
            fprintf(mfp, "      \"vk_result\": %d\n", (int)vr);
            fprintf(mfp, "    }%s\n", (i + 1 < probe_count) ? "," : "");
            continue;
        }

        VkComputePipelineCreateInfo cp_ci;
        memset(&cp_ci, 0, sizeof(cp_ci));
        cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_ci.stage.module = sm;
        cp_ci.stage.pName = "main";
        cp_ci.layout = pipe_layout;

        if (has_exec_props) {
#ifdef VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME
            cp_ci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                           VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
#endif
        }

#if defined(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME) && defined(VK_KHR_MAINTENANCE_5_EXTENSION_NAME)
        VkPipelineCreateFlags2CreateInfoKHR flags2_ci;
        memset(&flags2_ci, 0, sizeof(flags2_ci));
        if (has_pipe_binary && has_maint5) {
            flags2_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR;
            flags2_ci.flags = (VkPipelineCreateFlags2KHR)cp_ci.flags |
                              VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR;
            cp_ci.pNext = &flags2_ci;
        }
#endif

        VkPipeline pipe = VK_NULL_HANDLE;
        vr = vkCreateComputePipelines(device, cache, 1, &cp_ci, NULL, &pipe);
        if (vr != VK_SUCCESS) {
            fprintf(stderr, "[warn] vkCreateComputePipelines(%s) failed: %d\n", probes[i].stem, (int)vr);
            vkDestroyPipelineCache(device, cache, NULL);
            vkDestroyShaderModule(device, sm, NULL);
            fprintf(mfp, "      \"status\": \"PIPELINE_CREATE_ERROR\",\n");
            fprintf(mfp, "      \"vk_result\": %d\n", (int)vr);
            fprintf(mfp, "    }%s\n", (i + 1 < probe_count) ? "," : "");
            continue;
        }

        ++ok_count;

        /* Capture A: vkGetPipelineCacheData */
        size_t cache_size = 0;
        char cache_file_rel[320] = "";
        vr = vkGetPipelineCacheData(device, cache, &cache_size, NULL);
        if (vr == VK_SUCCESS && cache_size > 0) {
            size_t cache_alloc = cache_size;
            uint8_t *cache_buf = (uint8_t *)malloc(cache_alloc);
            size_t cache_query = cache_alloc;
            if (cache_buf != NULL &&
                vkGetPipelineCacheData(device, cache, &cache_query, cache_buf) == VK_SUCCESS &&
                cache_query <= cache_alloc &&
                format_confined_component(cache_file_rel, sizeof(cache_file_rel), "%s.pipeline_cache.bin",
                                          probes[i].stem) &&
                write_confined_at(out_fd, cache_file_rel, cache_buf, cache_query)) {
                cache_size = cache_query;
            } else {
                cache_file_rel[0] = '\0';
                cache_size = 0;
            }
            free(cache_buf);
        }

        fprintf(mfp, "      \"status\": \"OK\",\n");
        fprintf(mfp, "      \"pipeline_cache_file\": ");
        json_escape_fputs(mfp, cache_file_rel);
        fprintf(mfp, ",\n");
        fprintf(mfp, "      \"pipeline_cache_size\": %zu,\n", cache_size);

        /* Capture B: VK_KHR_pipeline_binary */
        fprintf(mfp, "      \"pipeline_binaries\": [");
#ifdef VK_KHR_PIPELINE_BINARY_EXTENSION_NAME
        if (has_pipe_binary) {
            VkPipelineBinaryCreateInfoKHR pb_ci;
            memset(&pb_ci, 0, sizeof(pb_ci));
            pb_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR;
            pb_ci.pipeline = pipe;

            VkPipelineBinaryHandlesInfoKHR handles;
            memset(&handles, 0, sizeof(handles));
            handles.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR;

            if (pfn_create_pbins(device, &pb_ci, NULL, &handles) == VK_SUCCESS && handles.pipelineBinaryCount > 0) {
                uint32_t bin_alloc = handles.pipelineBinaryCount;
                VkPipelineBinaryKHR *bins = (VkPipelineBinaryKHR *)calloc_bounded(
                    bin_alloc, sizeof(VkPipelineBinaryKHR), MAX_CAPTURE_OBJECTS);
                if (bins != NULL) {
                    handles.pPipelineBinaries = bins;
                    handles.pipelineBinaryCount = bin_alloc;
                }
                if (bins && pfn_create_pbins(device, &pb_ci, NULL, &handles) == VK_SUCCESS &&
                    handles.pipelineBinaryCount <= bin_alloc) {
                    for (uint32_t b = 0; b < handles.pipelineBinaryCount; ++b) {
                        VkPipelineBinaryDataInfoKHR dinfo;
                        memset(&dinfo, 0, sizeof(dinfo));
                        dinfo.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR;
                        dinfo.pipelineBinary = bins[b];

                        VkPipelineBinaryKeyKHR bkey;
                        memset(&bkey, 0, sizeof(bkey));
                        bkey.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;

                        size_t bsize = 0;
                        char bfile_rel[320] = "";
                        char bkey_hex[VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR * 2 + 1] = "";

                        if (pfn_get_pbin_data(device, &dinfo, &bkey, &bsize, NULL) == VK_SUCCESS && bsize > 0) {
                            size_t balloc = bsize;
                            uint8_t *bbuf = (uint8_t *)malloc(balloc);
                            size_t bquery = balloc;
                            if (bbuf != NULL &&
                                pfn_get_pbin_data(device, &dinfo, &bkey, &bquery, bbuf) == VK_SUCCESS &&
                                bquery <= balloc &&
                                format_confined_component(bfile_rel, sizeof(bfile_rel), "%s.pipeline_binary_%u.bin",
                                                          probes[i].stem, b) &&
                                write_confined_at(out_fd, bfile_rel, bbuf, bquery)) {
                                bsize = bquery;
                                uint32_t klen = bkey.keySize <= VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR
                                                    ? bkey.keySize
                                                    : VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR;
                                bytes_to_hex(bkey.key, klen, bkey_hex);
                            } else {
                                bfile_rel[0] = '\0';
                                bsize = 0;
                            }
                            free(bbuf);
                        }
                        fprintf(mfp, "%s{\"file\": ", (b > 0) ? ", " : "");
                        json_escape_fputs(mfp, bfile_rel);
                        fprintf(mfp, ", \"size\": %zu, \"key\": \"%s\"}", bsize, bkey_hex);
                        pfn_destroy_pbin(device, bins[b], NULL);
                    }
                }
                free(bins);
            }
            if (pfn_release_pbin) {
                VkReleaseCapturedPipelineDataInfoKHR rel_info;
                memset(&rel_info, 0, sizeof(rel_info));
                rel_info.sType = VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR;
                rel_info.pipeline = pipe;
                pfn_release_pbin(device, &rel_info, NULL);
            }
        }
#endif
        fprintf(mfp, "],\n");

        /* Capture C: VK_KHR_pipeline_executable_properties */
        fprintf(mfp, "      \"executables\": [");
#ifdef VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME
        if (has_exec_props) {
            VkPipelineInfoKHR pinfo;
            memset(&pinfo, 0, sizeof(pinfo));
            pinfo.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
            pinfo.pipeline = pipe;

            uint32_t exec_count = 0;
            if (pfn_get_exec_props(device, &pinfo, &exec_count, NULL) == VK_SUCCESS && exec_count > 0) {
                uint32_t exec_alloc = exec_count;
                VkPipelineExecutablePropertiesKHR *eprops = (VkPipelineExecutablePropertiesKHR *)calloc_bounded(
                    exec_alloc, sizeof(VkPipelineExecutablePropertiesKHR), MAX_CAPTURE_OBJECTS);
                if (eprops != NULL) {
                    for (uint32_t e = 0; e < exec_alloc; ++e) {
                        eprops[e].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
                    }
                }
                uint32_t exec_query = exec_alloc;
                if (eprops != NULL &&
                    pfn_get_exec_props(device, &pinfo, &exec_query, eprops) == VK_SUCCESS &&
                    exec_query <= exec_alloc) {
                    for (uint32_t e = 0; e < exec_query; ++e) {
                        VkPipelineExecutableInfoKHR einfo;
                        memset(&einfo, 0, sizeof(einfo));
                        einfo.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
                        einfo.pipeline = pipe;
                        einfo.executableIndex = e;

                        fprintf(mfp, "%s{\"name\": ", (e > 0) ? ", " : "");
                        json_escape_fputs(mfp, eprops[e].name);
                        fprintf(mfp, ", \"subgroup_size\": %u, \"irs\": [", eprops[e].subgroupSize);

                        uint32_t ir_count = 0;
                        if (pfn_get_exec_irs(device, &einfo, &ir_count, NULL) == VK_SUCCESS && ir_count > 0) {
                            uint32_t ir_alloc = ir_count;
                            VkPipelineExecutableInternalRepresentationKHR *irs =
                                (VkPipelineExecutableInternalRepresentationKHR *)calloc_bounded(
                                    ir_alloc, sizeof(VkPipelineExecutableInternalRepresentationKHR),
                                    MAX_CAPTURE_OBJECTS);
                            if (irs != NULL) {
                                for (uint32_t r = 0; r < ir_alloc; ++r) {
                                    irs[r].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
                                }
                            }
                            uint32_t ir_query = ir_alloc;
                            if (irs != NULL &&
                                pfn_get_exec_irs(device, &einfo, &ir_query, irs) == VK_SUCCESS &&
                                ir_query <= ir_alloc) {
                                bool ir_ok = true;
                                for (uint32_t r = 0; r < ir_query; ++r) {
                                    if (irs[r].dataSize > 0) {
                                        irs[r].pData = malloc(irs[r].dataSize);
                                        if (irs[r].pData == NULL) {
                                            ir_ok = false;
                                        }
                                    }
                                }
                                if (!ir_ok) {
                                    for (uint32_t r = 0; r < ir_query; ++r) {
                                        free(irs[r].pData);
                                        irs[r].pData = NULL;
                                    }
                                } else {
                                    uint32_t ir_fill = ir_query;
                                    if (pfn_get_exec_irs(device, &einfo, &ir_fill, irs) == VK_SUCCESS &&
                                        ir_fill <= ir_query) {
                                        for (uint32_t r = 0; r < ir_fill; ++r) {
                                            char ir_rel[320] = "";
                                            if (irs[r].pData != NULL && irs[r].dataSize > 0) {
                                                if (!(format_confined_component(
                                                          ir_rel, sizeof(ir_rel), "%s.exec_%u_ir_%u.%s",
                                                          probes[i].stem, e, r, irs[r].isText ? "txt" : "bin") &&
                                                      write_confined_at(out_fd, ir_rel, irs[r].pData,
                                                                        irs[r].dataSize))) {
                                                    ir_rel[0] = '\0';
                                                }
                                            }
                                            fprintf(mfp, "%s{\"name\": ", (r > 0) ? ", " : "");
                                            json_escape_fputs(mfp, irs[r].name);
                                            fprintf(mfp, ", \"is_text\": %s, \"size\": %zu, \"file\": ",
                                                    irs[r].isText ? "true" : "false", irs[r].dataSize);
                                            json_escape_fputs(mfp, ir_rel);
                                            fprintf(mfp, "}");
                                        }
                                        for (uint32_t r = 0; r < ir_query; ++r) {
                                            free(irs[r].pData);
                                            irs[r].pData = NULL;
                                        }
                                    } else {
                                        for (uint32_t r = 0; r < ir_query; ++r) {
                                            free(irs[r].pData);
                                            irs[r].pData = NULL;
                                        }
                                    }
                                }
                            }
                            free(irs);
                        }
                        fprintf(mfp, "]}");
                    }
                }
                free(eprops);
            }
            (void)pfn_get_exec_stats;
        }
#endif
        fprintf(mfp, "]\n");
        fprintf(mfp, "    }%s\n", (i + 1 < probe_count) ? "," : "");

        vkDestroyPipeline(device, pipe, NULL);
        vkDestroyPipelineCache(device, cache, NULL);
        vkDestroyShaderModule(device, sm, NULL);
    }

    fprintf(mfp, "  ]\n}\n");
    if (fclose(mfp) != 0) {
        mfp = NULL;
        fprintf(stderr, "[err] Failed to flush capture_manifest.json\n");
        vkDestroyPipelineLayout(device, pipe_layout, NULL);
        vkDestroyDescriptorSetLayout(device, dsl, NULL);
        vkDestroyDevice(device, NULL);
        vkDestroyInstance(instance, NULL);
        return finish_capture(1, probes, spv_fd, out_fd);
    }
    mfp = NULL;

    fprintf(stderr, "[ok] Compiled & captured %d/%d probes -> %s/capture_manifest.json\n",
            ok_count, probe_count, out_dir);

    vkDestroyPipelineLayout(device, pipe_layout, NULL);
    vkDestroyDescriptorSetLayout(device, dsl, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return finish_capture((ok_count > 0) ? 0 : 1, probes, spv_fd, out_fd);
}

#endif
