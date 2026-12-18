// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
/*
 * FreePVR — Standalone Black-Box Volcanic Vulkan Verification Harness
 *
 * Reproducible C11 Vulkan 1.2+ harness that independently verifies Volcanic GPU
 * shader encodings and command-stream behavior without proprietary disassemblers:
 *   1. --capture-graphics: compiles paired-twin GLSL graphics shader pairs (g00..g13)
 *      and fixed-function state twins (s00..s11), capturing both vkGetPipelineCacheData
 *      and VK_KHR_pipeline_binary blobs + graphics_capture_manifest.json.
 *   2. --run-hw: executes live GPU compute dispatches and 64x64 offscreen 3D render
 *      passes via vkQueueSubmit with host-visible readback and deterministic CPU
 *      oracle verification, writing sanitized hw_execution_report.json.
 *
 * Build (Android NDK / Linux):
 *   cc -std=c11 -O2 -Wall -Wextra -Werror -o vk_blackbox_verify probes/vk_blackbox_verify.c -lvulkan -lm
 */

#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_probe_common.h"

#define MAX_PHYS_DEVICES 64
#define MAX_QUEUE_FAMILIES 64
#define MAX_DEVICE_EXTS 4096
#define MAX_CAPTURE_OBJECTS 256
#define GFX_DIM 64U

static uint32_t fnv1a_u32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

static uint32_t dot4x8_acc_sat_u32(uint32_t a, uint32_t b, uint32_t acc) {
    uint64_t sum = acc;
    for (unsigned k = 0; k < 4U; ++k) {
        uint32_t ba = (a >> (k * 8U)) & 0xFFu;
        uint32_t bb = (b >> (k * 8U)) & 0xFFu;
        sum += (uint64_t)ba * (uint64_t)bb;
    }
    return (sum > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)sum;
}

static uint16_t f32_to_f16_simple(float val) {
    uint32_t u = 0;
    memcpy(&u, &val, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3FFu;
    if ((u & 0x7FFFFFFFu) == 0u) {
        return (uint16_t)sign;
    }
    if (exp <= 0) {
        return (uint16_t)sign;
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

#ifdef FREEPVR_BLACKBOX_SELFTEST

static int selftest_fail(const char *msg) {
    fprintf(stderr, "[self-test] FAIL: %s\n", msg);
    return 1;
}

int main(void) {
    if (!freepvr_component_is_confined("g00_min_vs_fs.vert.spv") ||
        freepvr_component_is_confined("../escape.bin") ||
        freepvr_component_is_confined("sub/file.bin")) {
        return selftest_fail("component confinement failed");
    }
    if (dot4x8_acc_sat_u32(0x01020304u, 0x05060708u, 10u) != (10u + 5u + 12u + 21u + 32u)) {
        return selftest_fail("dot4x8 reference mismatch");
    }
    if (dot4x8_acc_sat_u32(0xFFFFFFFFu, 0x02020202u, 0xFFFFFF00u) != 0xFFFFFFFFu) {
        return selftest_fail("dot4x8 saturation mismatch");
    }
    if (f32_to_f16_simple(1.0f) != 0x3C00u || f32_to_f16_simple(2.5f) != 0x4100u) {
        return selftest_fail("f16 conversion mismatch");
    }
    static const uint8_t sample[4] = {1u, 2u, 3u, 4u};
    if (fnv1a_u32(sample, sizeof(sample)) == 0u) {
        return selftest_fail("fnv1a degenerate");
    }

    char tmpl[] = "/tmp/freepvrbbXXXXXX";
    if (mkdtemp(tmpl) == NULL) {
        return selftest_fail("mkdtemp");
    }
    int dirfd = open(tmpl, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirfd < 0) {
        rmdir(tmpl);
        return selftest_fail("open tmpl");
    }
    int rc = 0;
    if (!freepvr_write_confined_at(dirfd, "ok.bin", sample, sizeof(sample)) ||
        freepvr_write_confined_at(dirfd, "../bad.bin", sample, sizeof(sample))) {
        rc = selftest_fail("confined write check failed");
        goto done;
    }
    size_t sz = 0;
    uint8_t *rd = freepvr_read_confined_at(dirfd, "ok.bin", &sz);
    if (rd == NULL || sz != sizeof(sample) || memcmp(rd, sample, sz) != 0) {
        free(rd);
        rc = selftest_fail("confined read check failed");
        goto done;
    }
    free(rd);
    printf("PASS\n");
done:
    unlinkat(dirfd, "ok.bin", 0);
    freepvr_close_fd(dirfd);
    rmdir(tmpl);
    return rc;
}

#else

#include <vulkan/vulkan.h>
#include "vk_khr_pipeline_binary_compat.h"

typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool cmd_pool;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceSubgroupProperties subgroup_props;
    VkPhysicalDeviceDriverProperties driver_props;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkFormat depth_fmt;
    bool shader_int64;
    bool bda;
    bool dot8;
    bool has_pipe_binary;
    bool has_maint5;
    bool pipe_binary_compressed;
    PFN_vkCreatePipelineBinariesKHR pfn_create_pbins;
    PFN_vkGetPipelineBinaryDataKHR pfn_get_pbin_data;
    PFN_vkDestroyPipelineBinaryKHR pfn_destroy_pbin;
    PFN_vkReleaseCapturedPipelineDataKHR pfn_release_pbin;
} VkCtx;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceAddress dev_addr;
    VkDeviceSize size;
    void *mapped;
} GpuBuf;

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
    VkFormat fmt;
    uint32_t width;
    uint32_t height;
    uint32_t mip_levels;
} GpuImg;

typedef struct {
    char name[64];
    char status[32];
    char detail[256];
    uint32_t checksum;
} HwTestResult;

typedef struct {
    const char *name;
    bool uses_vertex_input;
    uint32_t color_attachments;
    uint32_t subpass_mode; /* 0=rgba8, 1=mrt2, 2=subpass_rd, 3=depth_stencil */
} GfxPairDef;

typedef struct {
    const char *name;
    VkPrimitiveTopology topology;
    VkCullModeFlags cull_mode;
    VkFrontFace front_face;
    bool depth_test;
    bool depth_write;
    VkCompareOp depth_compare;
    bool depth_bias;
    bool stencil_test;
    bool blend_enable;
    VkSampleCountFlagBits samples;
    bool use_rgba16f;
} GfxStateTwinDef;

static const GfxPairDef GFX_PAIRS[] = {
    {"g00_min_vs_fs", false, 1u, 0u},
    {"g01_varying_linear", false, 1u, 0u},
    {"g02_varying_flat", false, 1u, 0u},
    {"g03_varying_noperspective", false, 1u, 0u},
    {"g04_fs_derivatives", false, 1u, 0u},
    {"g05_fs_tex_sample2d", false, 1u, 0u},
    {"g06_fs_tex_sample2d_lod", false, 1u, 0u},
    {"g07_fs_tex_sample2d_bias", false, 1u, 0u},
    {"g08_fs_discard_atst", false, 1u, 0u},
    {"g09_fs_fragdepth", false, 1u, 3u},
    {"g10_fs_builtins", false, 1u, 0u},
    {"g11_fs_subpass_psb_rd", false, 1u, 2u},
    {"g12_fs_mrt_2rt", false, 2u, 1u},
    {"g13_vs_vtx_attrib", true, 1u, 0u},
};

static const GfxStateTwinDef GFX_STATE_TWINS[] = {
    {"s00_base_tri_nocull", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, false, false, VK_COMPARE_OP_LESS, false, false, false, VK_SAMPLE_COUNT_1_BIT, false},
    {"s01_cull_back", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_BACK_BIT, VK_FRONT_FACE_COUNTER_CLOCKWISE, false, false, VK_COMPARE_OP_LESS, false, false, false, VK_SAMPLE_COUNT_1_BIT, false},
    {"s02_cull_front_cw", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_FRONT_BIT, VK_FRONT_FACE_CLOCKWISE, false, false, VK_COMPARE_OP_LESS, false, false, false, VK_SAMPLE_COUNT_1_BIT, false},
    {"s03_topo_strip", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, false, false, VK_COMPARE_OP_LESS, false, false, false, VK_SAMPLE_COUNT_1_BIT, false},
    {"s04_topo_line", VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, false, false, VK_COMPARE_OP_LESS, false, false, false, VK_SAMPLE_COUNT_1_BIT, false},
    {"s05_depth_less_write", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, true, true, VK_COMPARE_OP_LESS, false, false, false, VK_SAMPLE_COUNT_1_BIT, false},
    {"s06_depth_greater_nowrite", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, true, false, VK_COMPARE_OP_GREATER, false, false, false, VK_SAMPLE_COUNT_1_BIT, false},
    {"s07_depth_bias", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, true, true, VK_COMPARE_OP_LESS, true, false, false, VK_SAMPLE_COUNT_1_BIT, false},
    {"s08_stencil_two_sided", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, true, true, VK_COMPARE_OP_LESS, false, true, false, VK_SAMPLE_COUNT_1_BIT, false},
    {"s09_blend_alpha", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, false, false, VK_COMPARE_OP_LESS, false, false, true, VK_SAMPLE_COUNT_1_BIT, false},
    {"s10_msaa_4x", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, false, false, VK_COMPARE_OP_LESS, false, false, false, VK_SAMPLE_COUNT_4_BIT, false},
    {"s11_fmt_rgba16f", VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, false, false, VK_COMPARE_OP_LESS, false, false, false, VK_SAMPLE_COUNT_1_BIT, true},
};

static bool device_has_ext(const VkExtensionProperties *exts, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; ++i) {
        if (strcmp(exts[i].extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

static uint32_t find_mem_type(const VkCtx *ctx, uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u &&
            (ctx->mem_props.memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    return UINT32_MAX;
}

static bool init_vk_ctx(VkCtx *ctx, uint32_t device_index) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->depth_fmt = VK_FORMAT_UNDEFINED;

    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "freepvr_blackbox_verify";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "freepvr";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    if (vkCreateInstance(&ici, NULL, &ctx->instance) != VK_SUCCESS) {
        fprintf(stderr, "[err] vkCreateInstance failed\n");
        return false;
    }

    uint32_t phys_count = 0;
    if (vkEnumeratePhysicalDevices(ctx->instance, &phys_count, NULL) != VK_SUCCESS ||
        phys_count == 0 || phys_count > MAX_PHYS_DEVICES) {
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }
    VkPhysicalDevice *phys_devs = (VkPhysicalDevice *)freepvr_calloc_bounded(
        phys_count, sizeof(VkPhysicalDevice), MAX_PHYS_DEVICES);
    if (!phys_devs) {
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }
    uint32_t phys_alloc = phys_count;
    if (vkEnumeratePhysicalDevices(ctx->instance, &phys_count, phys_devs) != VK_SUCCESS ||
        phys_count > phys_alloc || device_index >= phys_count) {
        free(phys_devs);
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }
    ctx->phys = phys_devs[device_index];
    free(phys_devs);

    ctx->subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    ctx->driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    ctx->driver_props.pNext = &ctx->subgroup_props;
    void *props_pnext = &ctx->driver_props;

#ifdef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR
    VkPhysicalDevicePipelineBinaryPropertiesKHR pbin_props;
    memset(&pbin_props, 0, sizeof(pbin_props));
    pbin_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR;
    pbin_props.pNext = props_pnext;
    props_pnext = &pbin_props;
#endif

    VkPhysicalDeviceProperties2 props2;
    memset(&props2, 0, sizeof(props2));
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = props_pnext;
    vkGetPhysicalDeviceProperties2(ctx->phys, &props2);
    ctx->props = props2.properties;
    vkGetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->mem_props);

    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(ctx->phys, VK_FORMAT_D32_SFLOAT_S8_UINT, &fp);
    if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
        ctx->depth_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
    } else {
        vkGetPhysicalDeviceFormatProperties(ctx->phys, VK_FORMAT_D24_UNORM_S8_UINT, &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
            ctx->depth_fmt = VK_FORMAT_D24_UNORM_S8_UINT;
        }
    }

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, NULL);
    if (qf_count == 0 || qf_count > MAX_QUEUE_FAMILIES) {
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }
    VkQueueFamilyProperties *qf_props = (VkQueueFamilyProperties *)freepvr_calloc_bounded(
        qf_count, sizeof(VkQueueFamilyProperties), MAX_QUEUE_FAMILIES);
    if (!qf_props) {
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }
    uint32_t qf_alloc = qf_count;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, qf_props);
    if (qf_count > qf_alloc) {
        qf_count = qf_alloc;
    }
    ctx->queue_family = UINT32_MAX;
    const VkQueueFlags req_qf = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qf_props[i].queueFlags & req_qf) == req_qf) {
            ctx->queue_family = i;
            break;
        }
    }
    free(qf_props);
    if (ctx->queue_family == UINT32_MAX) {
        fprintf(stderr, "[err] No combined graphics+compute queue family\n");
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }

    uint32_t ext_count = 0;
    if (vkEnumerateDeviceExtensionProperties(ctx->phys, NULL, &ext_count, NULL) != VK_SUCCESS ||
        ext_count > MAX_DEVICE_EXTS) {
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }
    VkExtensionProperties *exts = NULL;
    if (ext_count > 0) {
        exts = (VkExtensionProperties *)freepvr_calloc_bounded(
            ext_count, sizeof(VkExtensionProperties), MAX_DEVICE_EXTS);
        if (!exts) {
            vkDestroyInstance(ctx->instance, NULL);
            return false;
        }
        uint32_t ext_alloc = ext_count;
        if (vkEnumerateDeviceExtensionProperties(ctx->phys, NULL, &ext_count, exts) != VK_SUCCESS ||
            ext_count > ext_alloc) {
            free(exts);
            vkDestroyInstance(ctx->instance, NULL);
            return false;
        }
    }

    bool ext_pbin = device_has_ext(exts, ext_count, VK_KHR_PIPELINE_BINARY_EXTENSION_NAME);
    bool ext_m5 = device_has_ext(exts, ext_count, VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
    bool ext_dot8 = device_has_ext(exts, ext_count, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
#else
    bool ext_dot8 = false;
#endif
    free(exts);

    VkPhysicalDeviceVulkan12Features avail_vk12;
    memset(&avail_vk12, 0, sizeof(avail_vk12));
    avail_vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    void *fchain = &avail_vk12;

    VkPhysicalDevicePipelineBinaryFeaturesKHR avail_pbin;
    memset(&avail_pbin, 0, sizeof(avail_pbin));
    avail_pbin.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR;
    if (ext_pbin) {
        avail_pbin.pNext = fchain;
        fchain = &avail_pbin;
    }

#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
    VkPhysicalDeviceShaderIntegerDotProductFeatures avail_dot8;
    memset(&avail_dot8, 0, sizeof(avail_dot8));
    avail_dot8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    if (ext_dot8 || ctx->props.apiVersion >= VK_API_VERSION_1_3) {
        avail_dot8.pNext = fchain;
        fchain = &avail_dot8;
    }
#endif

    VkPhysicalDeviceFeatures2 avail_f2;
    memset(&avail_f2, 0, sizeof(avail_f2));
    avail_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    avail_f2.pNext = fchain;
    vkGetPhysicalDeviceFeatures2(ctx->phys, &avail_f2);

    const char *enabled_exts[8];
    uint32_t enabled_ext_count = 0;

    VkPhysicalDeviceVulkan12Features en_vk12;
    memset(&en_vk12, 0, sizeof(en_vk12));
    en_vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en_vk12.bufferDeviceAddress = avail_vk12.bufferDeviceAddress;
    void *dev_pnext = &en_vk12;

    VkPhysicalDevicePipelineBinaryFeaturesKHR en_pbin;
    memset(&en_pbin, 0, sizeof(en_pbin));
    en_pbin.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR;
    if (ext_pbin && avail_pbin.pipelineBinaries) {
        en_pbin.pipelineBinaries = VK_TRUE;
        en_pbin.pNext = dev_pnext;
        dev_pnext = &en_pbin;
        enabled_exts[enabled_ext_count++] = VK_KHR_PIPELINE_BINARY_EXTENSION_NAME;
        ctx->has_pipe_binary = true;
        if (ext_m5) {
            enabled_exts[enabled_ext_count++] = VK_KHR_MAINTENANCE_5_EXTENSION_NAME;
            ctx->has_maint5 = true;
        }
    }

#ifdef VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME
    VkPhysicalDeviceShaderIntegerDotProductFeatures en_dot8;
    memset(&en_dot8, 0, sizeof(en_dot8));
    en_dot8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
    if ((ext_dot8 || ctx->props.apiVersion >= VK_API_VERSION_1_3) && avail_dot8.shaderIntegerDotProduct) {
        en_dot8.shaderIntegerDotProduct = VK_TRUE;
        en_dot8.pNext = dev_pnext;
        dev_pnext = &en_dot8;
        if (ext_dot8 && ctx->props.apiVersion < VK_API_VERSION_1_3) {
            enabled_exts[enabled_ext_count++] = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
        }
        ctx->dot8 = true;
    }
#endif

    VkPhysicalDeviceFeatures en_feats;
    memset(&en_feats, 0, sizeof(en_feats));
    en_feats.shaderInt64 = avail_f2.features.shaderInt64;
    en_feats.depthBiasClamp = avail_f2.features.depthBiasClamp;
    en_feats.fragmentStoresAndAtomics = avail_f2.features.fragmentStoresAndAtomics;

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = ctx->queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = dev_pnext;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = enabled_ext_count;
    dci.ppEnabledExtensionNames = enabled_exts;
    dci.pEnabledFeatures = &en_feats;

    if (vkCreateDevice(ctx->phys, &dci, NULL, &ctx->device) != VK_SUCCESS) {
        fprintf(stderr, "[err] vkCreateDevice failed\n");
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }

    ctx->shader_int64 = (en_feats.shaderInt64 == VK_TRUE);
    ctx->bda = (en_vk12.bufferDeviceAddress == VK_TRUE);
#ifdef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR
    ctx->pipe_binary_compressed = ctx->has_pipe_binary && (pbin_props.pipelineBinaryCompressedData == VK_TRUE);
#endif

    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);

    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = ctx->queue_family;
    if (vkCreateCommandPool(ctx->device, &cpci, NULL, &ctx->cmd_pool) != VK_SUCCESS) {
        vkDestroyDevice(ctx->device, NULL);
        vkDestroyInstance(ctx->instance, NULL);
        return false;
    }

    if (ctx->has_pipe_binary) {
        ctx->pfn_create_pbins = (PFN_vkCreatePipelineBinariesKHR)vkGetDeviceProcAddr(ctx->device, "vkCreatePipelineBinariesKHR");
        ctx->pfn_get_pbin_data = (PFN_vkGetPipelineBinaryDataKHR)vkGetDeviceProcAddr(ctx->device, "vkGetPipelineBinaryDataKHR");
        ctx->pfn_destroy_pbin = (PFN_vkDestroyPipelineBinaryKHR)vkGetDeviceProcAddr(ctx->device, "vkDestroyPipelineBinaryKHR");
        ctx->pfn_release_pbin = (PFN_vkReleaseCapturedPipelineDataKHR)vkGetDeviceProcAddr(ctx->device, "vkReleaseCapturedPipelineDataKHR");
        if (!ctx->pfn_create_pbins || !ctx->pfn_get_pbin_data || !ctx->pfn_destroy_pbin) {
            ctx->has_pipe_binary = false;
        }
    }

    fprintf(stderr,
            "[info] GPU: %s (vendor=0x%04x device=0x%04x subgroup=%u bda=%d int64=%d dot8=%d pbin=%d maint5=%d)\n",
            ctx->props.deviceName, ctx->props.vendorID, ctx->props.deviceID,
            ctx->subgroup_props.subgroupSize, (int)ctx->bda, (int)ctx->shader_int64,
            (int)ctx->dot8, (int)ctx->has_pipe_binary, (int)ctx->has_maint5);
    return true;
}

static void destroy_vk_ctx(VkCtx *ctx) {
    if (ctx->cmd_pool) {
        vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
    }
    if (ctx->device) {
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) {
        vkDestroyInstance(ctx->instance, NULL);
    }
}

static bool create_gpu_buf(const VkCtx *ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                           VkMemoryPropertyFlags mem_flags, bool need_bda, GpuBuf *out) {
    memset(out, 0, sizeof(*out));
    out->size = size;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bci, NULL, &out->buf) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(ctx->device, out->buf, &mr);
    uint32_t mtype = find_mem_type(ctx, mr.memoryTypeBits, mem_flags);
    if (mtype == UINT32_MAX) {
        vkDestroyBuffer(ctx->device, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateFlagsInfo mafi;
    memset(&mafi, 0, sizeof(mafi));
    mafi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext = need_bda ? &mafi : NULL;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mtype;
    if (vkAllocateMemory(ctx->device, &mai, NULL, &out->mem) != VK_SUCCESS) {
        vkDestroyBuffer(ctx->device, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        return false;
    }
    if (vkBindBufferMemory(ctx->device, out->buf, out->mem, 0) != VK_SUCCESS) {
        vkFreeMemory(ctx->device, out->mem, NULL);
        vkDestroyBuffer(ctx->device, out->buf, NULL);
        out->buf = VK_NULL_HANDLE;
        out->mem = VK_NULL_HANDLE;
        return false;
    }
    if (mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        if (vkMapMemory(ctx->device, out->mem, 0, size, 0, &out->mapped) != VK_SUCCESS) {
            vkFreeMemory(ctx->device, out->mem, NULL);
            vkDestroyBuffer(ctx->device, out->buf, NULL);
            out->buf = VK_NULL_HANDLE;
            out->mem = VK_NULL_HANDLE;
            return false;
        }
    }
    if (need_bda) {
        VkBufferDeviceAddressInfo bdai;
        memset(&bdai, 0, sizeof(bdai));
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = out->buf;
        out->dev_addr = vkGetBufferDeviceAddress(ctx->device, &bdai);
    }
    return true;
}

static void destroy_gpu_buf(const VkCtx *ctx, GpuBuf *b) {
    if (b->mapped) {
        vkUnmapMemory(ctx->device, b->mem);
    }
    if (b->buf) {
        vkDestroyBuffer(ctx->device, b->buf, NULL);
    }
    if (b->mem) {
        vkFreeMemory(ctx->device, b->mem, NULL);
    }
    memset(b, 0, sizeof(*b));
}

static bool create_gpu_img(const VkCtx *ctx, uint32_t w, uint32_t h, uint32_t mips,
                           VkSampleCountFlagBits samples, VkFormat fmt,
                           VkImageUsageFlags usage, VkImageAspectFlags aspect, GpuImg *out) {
    memset(out, 0, sizeof(*out));
    out->fmt = fmt;
    out->width = w;
    out->height = h;
    out->mip_levels = mips;

    VkImageCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent.width = w;
    ici.extent.height = h;
    ici.extent.depth = 1;
    ici.mipLevels = mips;
    ici.arrayLayers = 1;
    ici.samples = samples;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(ctx->device, &ici, NULL, &out->img) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(ctx->device, out->img, &mr);
    uint32_t mtype = find_mem_type(ctx, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mtype == UINT32_MAX) {
        mtype = find_mem_type(ctx, mr.memoryTypeBits, 0);
    }
    if (mtype == UINT32_MAX) {
        vkDestroyImage(ctx->device, out->img, NULL);
        return false;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mtype;
    if (vkAllocateMemory(ctx->device, &mai, NULL, &out->mem) != VK_SUCCESS ||
        vkBindImageMemory(ctx->device, out->img, out->mem, 0) != VK_SUCCESS) {
        if (out->mem) vkFreeMemory(ctx->device, out->mem, NULL);
        vkDestroyImage(ctx->device, out->img, NULL);
        return false;
    }

    VkImageViewCreateInfo ivci;
    memset(&ivci, 0, sizeof(ivci));
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = out->img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = fmt;
    ivci.subresourceRange.aspectMask = aspect;
    ivci.subresourceRange.baseMipLevel = 0;
    ivci.subresourceRange.levelCount = mips;
    ivci.subresourceRange.baseArrayLayer = 0;
    ivci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(ctx->device, &ivci, NULL, &out->view) != VK_SUCCESS) {
        vkFreeMemory(ctx->device, out->mem, NULL);
        vkDestroyImage(ctx->device, out->img, NULL);
        return false;
    }
    return true;
}

static void destroy_gpu_img(const VkCtx *ctx, GpuImg *g) {
    if (g->view) vkDestroyImageView(ctx->device, g->view, NULL);
    if (g->img) vkDestroyImage(ctx->device, g->img, NULL);
    if (g->mem) vkFreeMemory(ctx->device, g->mem, NULL);
    memset(g, 0, sizeof(*g));
}

static VkCommandBuffer begin_cmd(const VkCtx *ctx) {
    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(ctx->device, &cbai, &cmd) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    VkCommandBufferBeginInfo cbbi;
    memset(&cbbi, 0, sizeof(cbbi));
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &cbbi) != VK_SUCCESS) {
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        return VK_NULL_HANDLE;
    }
    return cmd;
}

static bool submit_wait_cmd(const VkCtx *ctx, VkCommandBuffer cmd) {
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        return false;
    }
    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    if (vkCreateFence(ctx->device, &fci, NULL, &fence) != VK_SUCCESS) {
        vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
        return false;
    }
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkResult sr = vkQueueSubmit(ctx->queue, 1, &si, fence);
    if (sr == VK_SUCCESS) {
        sr = vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, 5000000000ULL);
    }
    vkDestroyFence(ctx->device, fence, NULL);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &cmd);
    return sr == VK_SUCCESS;
}

static void cmd_img_barrier(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
                            uint32_t base_mip, uint32_t mip_cnt,
                            VkImageLayout old_l, VkImageLayout new_l,
                            VkAccessFlags src_acc, VkAccessFlags dst_acc,
                            VkPipelineStageFlags src_stg, VkPipelineStageFlags dst_stg) {
    VkImageMemoryBarrier b;
    memset(&b, 0, sizeof(b));
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = src_acc;
    b.dstAccessMask = dst_acc;
    b.oldLayout = old_l;
    b.newLayout = new_l;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange.aspectMask = aspect;
    b.subresourceRange.baseMipLevel = base_mip;
    b.subresourceRange.levelCount = mip_cnt;
    b.subresourceRange.baseArrayLayer = 0;
    b.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(cmd, src_stg, dst_stg, 0, 0, NULL, 0, NULL, 1, &b);
}

static VkShaderModule load_shader_module(const VkCtx *ctx, int dirfd, const char *filename) {
    size_t sz = 0;
    uint8_t *code = freepvr_read_confined_at(dirfd, filename, &sz);
    if (!code) {
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = sz;
    ci.pCode = (const uint32_t *)code;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx->device, &ci, NULL, &sm) != VK_SUCCESS) {
        sm = VK_NULL_HANDLE;
    }
    free(code);
    return sm;
}

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkRenderPass rp_rgba8;
    VkRenderPass rp_mrt2;
    VkRenderPass rp_subpass;
    VkRenderPass rp_depth_stencil;
    VkRenderPass rp_depth_stencil_load;
    VkRenderPass rp_msaa4;
    VkRenderPass rp_rgba16f;
} GfxEnv;

static bool create_single_color_rp(const VkCtx *ctx, VkFormat fmt, VkSampleCountFlagBits samples,
                                   bool with_resolve, VkAttachmentLoadOp load_op,
                                   VkImageLayout init_layout, VkImageLayout final_layout,
                                   VkRenderPass *out) {
    VkAttachmentDescription atts[2];
    memset(atts, 0, sizeof(atts));
    atts[0].format = fmt;
    atts[0].samples = samples;
    atts[0].loadOp = load_op;
    atts[0].storeOp = with_resolve ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
    atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[0].initialLayout = init_layout;
    atts[0].finalLayout = with_resolve ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : final_layout;

    VkAttachmentReference col_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference res_ref = {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    if (with_resolve) {
        atts[1].format = fmt;
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[1].finalLayout = final_layout;
    }

    VkSubpassDescription sub;
    memset(&sub, 0, sizeof(sub));
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &col_ref;
    sub.pResolveAttachments = with_resolve ? &res_ref : NULL;

    VkRenderPassCreateInfo rpci;
    memset(&rpci, 0, sizeof(rpci));
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = with_resolve ? 2u : 1u;
    rpci.pAttachments = atts;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    return vkCreateRenderPass(ctx->device, &rpci, NULL, out) == VK_SUCCESS;
}

static bool init_gfx_env(const VkCtx *ctx, GfxEnv *env) {
    memset(env, 0, sizeof(*env));
    VkDescriptorSetLayoutBinding bindings[2];
    memset(bindings, 0, sizeof(bindings));
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dsl_ci;
    memset(&dsl_ci, 0, sizeof(dsl_ci));
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = 2;
    dsl_ci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx->device, &dsl_ci, NULL, &env->dsl) != VK_SUCCESS) {
        return false;
    }

    VkPipelineLayoutCreateInfo pl_ci;
    memset(&pl_ci, 0, sizeof(pl_ci));
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &env->dsl;
    if (vkCreatePipelineLayout(ctx->device, &pl_ci, NULL, &env->pl) != VK_SUCCESS) {
        return false;
    }

    if (!create_single_color_rp(ctx, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, false,
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_IMAGE_LAYOUT_UNDEFINED,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, &env->rp_rgba8) ||
        !create_single_color_rp(ctx, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT, true,
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_IMAGE_LAYOUT_UNDEFINED,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, &env->rp_msaa4) ||
        !create_single_color_rp(ctx, VK_FORMAT_R16G16B16A16_SFLOAT, VK_SAMPLE_COUNT_1_BIT, false,
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_IMAGE_LAYOUT_UNDEFINED,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, &env->rp_rgba16f)) {
        return false;
    }

    /* MRT 2-color RP */
    VkAttachmentDescription mrt_atts[2];
    memset(mrt_atts, 0, sizeof(mrt_atts));
    for (int i = 0; i < 2; ++i) {
        mrt_atts[i].format = VK_FORMAT_R8G8B8A8_UNORM;
        mrt_atts[i].samples = VK_SAMPLE_COUNT_1_BIT;
        mrt_atts[i].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        mrt_atts[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        mrt_atts[i].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        mrt_atts[i].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        mrt_atts[i].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        mrt_atts[i].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }
    VkAttachmentReference mrt_refs[2] = {{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
                                         {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
    VkSubpassDescription mrt_sub;
    memset(&mrt_sub, 0, sizeof(mrt_sub));
    mrt_sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    mrt_sub.colorAttachmentCount = 2;
    mrt_sub.pColorAttachments = mrt_refs;
    VkRenderPassCreateInfo mrt_ci;
    memset(&mrt_ci, 0, sizeof(mrt_ci));
    mrt_ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    mrt_ci.attachmentCount = 2;
    mrt_ci.pAttachments = mrt_atts;
    mrt_ci.subpassCount = 1;
    mrt_ci.pSubpasses = &mrt_sub;
    if (vkCreateRenderPass(ctx->device, &mrt_ci, NULL, &env->rp_mrt2) != VK_SUCCESS) {
        return false;
    }

    /* 2-subpass RP for subpassLoad (PSB_RD) */
    VkAttachmentDescription sp_atts[2];
    memset(sp_atts, 0, sizeof(sp_atts));
    sp_atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    sp_atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
    sp_atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    sp_atts[0].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    sp_atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    sp_atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    sp_atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    sp_atts[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    sp_atts[1] = sp_atts[0];
    sp_atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    sp_atts[1].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    VkAttachmentReference sp0_col = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference sp1_inp = {0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkAttachmentReference sp1_col = {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sp_subs[2];
    memset(sp_subs, 0, sizeof(sp_subs));
    sp_subs[0].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp_subs[0].colorAttachmentCount = 1;
    sp_subs[0].pColorAttachments = &sp0_col;
    sp_subs[1].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp_subs[1].inputAttachmentCount = 1;
    sp_subs[1].pInputAttachments = &sp1_inp;
    sp_subs[1].colorAttachmentCount = 1;
    sp_subs[1].pColorAttachments = &sp1_col;

    VkSubpassDependency sp_dep;
    memset(&sp_dep, 0, sizeof(sp_dep));
    sp_dep.srcSubpass = 0;
    sp_dep.dstSubpass = 1;
    sp_dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    sp_dep.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    sp_dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    sp_dep.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
    sp_dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

    VkRenderPassCreateInfo sp_ci;
    memset(&sp_ci, 0, sizeof(sp_ci));
    sp_ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    sp_ci.attachmentCount = 2;
    sp_ci.pAttachments = sp_atts;
    sp_ci.subpassCount = 2;
    sp_ci.pSubpasses = sp_subs;
    sp_ci.dependencyCount = 1;
    sp_ci.pDependencies = &sp_dep;
    if (vkCreateRenderPass(ctx->device, &sp_ci, NULL, &env->rp_subpass) != VK_SUCCESS) {
        return false;
    }

    /* Depth+stencil RPs (clear and ZLS load) */
    for (int mode = 0; mode < 2; ++mode) {
        VkAttachmentDescription ds_atts[2];
        memset(ds_atts, 0, sizeof(ds_atts));
        ds_atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        ds_atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        ds_atts[0].loadOp = (mode == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        ds_atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ds_atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ds_atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        ds_atts[0].initialLayout = (mode == 0) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ds_atts[0].finalLayout = (mode == 0) ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        ds_atts[1].format = ctx->depth_fmt;
        ds_atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        ds_atts[1].loadOp = (mode == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        ds_atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ds_atts[1].stencilLoadOp = (mode == 0) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        ds_atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        ds_atts[1].initialLayout = (mode == 0) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        ds_atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference c_ref = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference d_ref = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription ds_sub;
        memset(&ds_sub, 0, sizeof(ds_sub));
        ds_sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        ds_sub.colorAttachmentCount = 1;
        ds_sub.pColorAttachments = &c_ref;
        ds_sub.pDepthStencilAttachment = &d_ref;

        VkRenderPassCreateInfo ds_ci;
        memset(&ds_ci, 0, sizeof(ds_ci));
        ds_ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        ds_ci.attachmentCount = 2;
        ds_ci.pAttachments = ds_atts;
        ds_ci.subpassCount = 1;
        ds_ci.pSubpasses = &ds_sub;
        VkRenderPass *dst_rp = (mode == 0) ? &env->rp_depth_stencil : &env->rp_depth_stencil_load;
        if (vkCreateRenderPass(ctx->device, &ds_ci, NULL, dst_rp) != VK_SUCCESS) {
            return false;
        }
    }
    return true;
}

static void destroy_gfx_env(const VkCtx *ctx, GfxEnv *env) {
    if (env->rp_rgba8) vkDestroyRenderPass(ctx->device, env->rp_rgba8, NULL);
    if (env->rp_mrt2) vkDestroyRenderPass(ctx->device, env->rp_mrt2, NULL);
    if (env->rp_subpass) vkDestroyRenderPass(ctx->device, env->rp_subpass, NULL);
    if (env->rp_depth_stencil) vkDestroyRenderPass(ctx->device, env->rp_depth_stencil, NULL);
    if (env->rp_depth_stencil_load) vkDestroyRenderPass(ctx->device, env->rp_depth_stencil_load, NULL);
    if (env->rp_msaa4) vkDestroyRenderPass(ctx->device, env->rp_msaa4, NULL);
    if (env->rp_rgba16f) vkDestroyRenderPass(ctx->device, env->rp_rgba16f, NULL);
    if (env->pl) vkDestroyPipelineLayout(ctx->device, env->pl, NULL);
    if (env->dsl) vkDestroyDescriptorSetLayout(ctx->device, env->dsl, NULL);
    memset(env, 0, sizeof(*env));
}

static bool build_gfx_pipeline(const VkCtx *ctx, const GfxEnv *env, VkPipelineCache cache,
                               VkShaderModule vs, VkShaderModule fs, VkRenderPass rp, uint32_t subpass,
                               uint32_t color_count, bool uses_vertex_input,
                               const GfxStateTwinDef *st, uint32_t sample_mask_val,
                               bool capture_data, VkPipeline *out_pipe) {
    VkPipelineShaderStageCreateInfo stages[2];
    memset(stages, 0, sizeof(stages));
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";

    VkVertexInputBindingDescription vbind;
    memset(&vbind, 0, sizeof(vbind));
    vbind.binding = 0;
    vbind.stride = 6u * sizeof(float);
    vbind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription vattrs[2];
    memset(vattrs, 0, sizeof(vattrs));
    vattrs[0].location = 0;
    vattrs[0].binding = 0;
    vattrs[0].format = VK_FORMAT_R32G32_SFLOAT;
    vattrs[0].offset = 0;
    vattrs[1].location = 1;
    vattrs[1].binding = 0;
    vattrs[1].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    vattrs[1].offset = 2u * sizeof(float);

    VkPipelineVertexInputStateCreateInfo vi;
    memset(&vi, 0, sizeof(vi));
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    if (uses_vertex_input) {
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &vbind;
        vi.vertexAttributeDescriptionCount = 2;
        vi.pVertexAttributeDescriptions = vattrs;
    }

    VkPipelineInputAssemblyStateCreateInfo ia;
    memset(&ia, 0, sizeof(ia));
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = st ? st->topology : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    ia.primitiveRestartEnable = (ia.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP) ? VK_TRUE : VK_FALSE;

    VkViewport vp = {0.0f, 0.0f, (float)GFX_DIM, (float)GFX_DIM, 0.0f, 1.0f};
    VkRect2D sc = {{0, 0}, {GFX_DIM, GFX_DIM}};
    VkPipelineViewportStateCreateInfo vps;
    memset(&vps, 0, sizeof(vps));
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;

    VkPipelineRasterizationStateCreateInfo rs;
    memset(&rs, 0, sizeof(rs));
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = st ? st->cull_mode : VK_CULL_MODE_NONE;
    rs.frontFace = st ? st->front_face : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    if (st && st->depth_bias) {
        rs.depthBiasEnable = VK_TRUE;
        rs.depthBiasConstantFactor = 1.5f;
        rs.depthBiasSlopeFactor = 1.0f;
    }

    VkPipelineMultisampleStateCreateInfo ms;
    memset(&ms, 0, sizeof(ms));
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = st ? st->samples : VK_SAMPLE_COUNT_1_BIT;
    VkSampleMask smask = sample_mask_val;
    if (sample_mask_val != 0xFFFFFFFFu) {
        ms.pSampleMask = &smask;
    }

    VkPipelineDepthStencilStateCreateInfo ds;
    memset(&ds, 0, sizeof(ds));
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    if (st && st->depth_test) {
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = st->depth_write ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = st->depth_compare;
    }
    if (st && st->stencil_test) {
        ds.stencilTestEnable = VK_TRUE;
        ds.front.failOp = VK_STENCIL_OP_KEEP;
        ds.front.passOp = VK_STENCIL_OP_REPLACE;
        ds.front.depthFailOp = VK_STENCIL_OP_KEEP;
        ds.front.compareOp = VK_COMPARE_OP_ALWAYS;
        ds.front.compareMask = 0xFFu;
        ds.front.writeMask = 0xFFu;
        ds.front.reference = 5u;
        ds.back = ds.front;
        ds.back.passOp = VK_STENCIL_OP_INVERT;
        ds.back.reference = 3u;
    }

    VkPipelineColorBlendAttachmentState cbas[2];
    memset(cbas, 0, sizeof(cbas));
    for (uint32_t i = 0; i < color_count && i < 2u; ++i) {
        cbas[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        if (st && st->blend_enable) {
            cbas[i].blendEnable = VK_TRUE;
            cbas[i].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            cbas[i].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cbas[i].colorBlendOp = VK_BLEND_OP_ADD;
            cbas[i].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cbas[i].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            cbas[i].alphaBlendOp = VK_BLEND_OP_ADD;
        }
    }
    VkPipelineColorBlendStateCreateInfo cb;
    memset(&cb, 0, sizeof(cb));
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = color_count;
    cb.pAttachments = cbas;

    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn;
    memset(&dyn, 0, sizeof(dyn));
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkGraphicsPipelineCreateInfo gpci;
    memset(&gpci, 0, sizeof(gpci));
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vps;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = env->pl;
    gpci.renderPass = rp;
    gpci.subpass = subpass;

    VkPipelineCreateFlags2CreateInfoKHR flags2;
    memset(&flags2, 0, sizeof(flags2));
    if (capture_data && ctx->has_pipe_binary && ctx->has_maint5) {
        flags2.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR;
        flags2.flags = FREEPVR_VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR;
        gpci.pNext = &flags2;
    }

    return vkCreateGraphicsPipelines(ctx->device, cache, 1, &gpci, NULL, out_pipe) == VK_SUCCESS;
}

static bool dump_pipeline_artifacts(const VkCtx *ctx, int out_fd, FILE *mfp, const char *name,
                                    const char *kind, VkPipelineCache cache, VkPipeline pipe) {
    size_t cache_sz = 0;
    char cache_rel[320] = "";
    if (vkGetPipelineCacheData(ctx->device, cache, &cache_sz, NULL) == VK_SUCCESS && cache_sz > 0) {
        uint8_t *buf = (uint8_t *)malloc(cache_sz);
        size_t q = cache_sz;
        if (buf && vkGetPipelineCacheData(ctx->device, cache, &q, buf) == VK_SUCCESS && q <= cache_sz &&
            freepvr_format_confined_component(cache_rel, sizeof(cache_rel), "%s.pipeline_cache.bin", name) &&
            freepvr_write_confined_at(out_fd, cache_rel, buf, q)) {
            cache_sz = q;
        } else {
            cache_rel[0] = '\0';
            cache_sz = 0;
        }
        free(buf);
    }

    fprintf(mfp, "    {\n      \"name\": ");
    freepvr_json_escape_fputs(mfp, name);
    fprintf(mfp, ",\n      \"kind\": ");
    freepvr_json_escape_fputs(mfp, kind);
    fprintf(mfp, ",\n      \"status\": \"OK\",\n      \"pipeline_cache_file\": ");
    freepvr_json_escape_fputs(mfp, cache_rel);
    fprintf(mfp, ",\n      \"pipeline_cache_size\": %zu,\n      \"pipeline_binaries\": [", cache_sz);

    if (ctx->has_pipe_binary) {
        VkPipelineBinaryCreateInfoKHR pb_ci;
        memset(&pb_ci, 0, sizeof(pb_ci));
        pb_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR;
        pb_ci.pipeline = pipe;

        VkPipelineBinaryHandlesInfoKHR handles;
        memset(&handles, 0, sizeof(handles));
        handles.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR;

        if (ctx->pfn_create_pbins(ctx->device, &pb_ci, NULL, &handles) == VK_SUCCESS &&
            handles.pipelineBinaryCount > 0) {
            uint32_t alloc_n = handles.pipelineBinaryCount;
            VkPipelineBinaryKHR *bins = (VkPipelineBinaryKHR *)freepvr_calloc_bounded(
                alloc_n, sizeof(VkPipelineBinaryKHR), MAX_CAPTURE_OBJECTS);
            if (bins) {
                handles.pPipelineBinaries = bins;
                handles.pipelineBinaryCount = alloc_n;
                if (ctx->pfn_create_pbins(ctx->device, &pb_ci, NULL, &handles) == VK_SUCCESS &&
                    handles.pipelineBinaryCount <= alloc_n) {
                    for (uint32_t b = 0; b < handles.pipelineBinaryCount; ++b) {
                        VkPipelineBinaryDataInfoKHR di;
                        memset(&di, 0, sizeof(di));
                        di.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR;
                        di.pipelineBinary = bins[b];
                        VkPipelineBinaryKeyKHR bk;
                        memset(&bk, 0, sizeof(bk));
                        bk.sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;

                        size_t bsz = 0;
                        char brel[320] = "";
                        char khex[VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR * 2 + 1] = "";
                        if (ctx->pfn_get_pbin_data(ctx->device, &di, &bk, &bsz, NULL) == VK_SUCCESS && bsz > 0) {
                            uint8_t *bb = (uint8_t *)malloc(bsz);
                            size_t bq = bsz;
                            if (bb && ctx->pfn_get_pbin_data(ctx->device, &di, &bk, &bq, bb) == VK_SUCCESS &&
                                bq <= bsz &&
                                freepvr_format_confined_component(brel, sizeof(brel), "%s.pipeline_binary_%u.bin", name, b) &&
                                freepvr_write_confined_at(out_fd, brel, bb, bq)) {
                                bsz = bq;
                                uint32_t kl = bk.keySize <= VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR
                                                  ? bk.keySize : VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR;
                                freepvr_bytes_to_hex(bk.key, kl, khex);
                            } else {
                                brel[0] = '\0';
                                bsz = 0;
                            }
                            free(bb);
                        }
                        fprintf(mfp, "%s{\"file\": ", (b > 0) ? ", " : "");
                        freepvr_json_escape_fputs(mfp, brel);
                        fprintf(mfp, ", \"size\": %zu, \"key\": \"%s\"}", bsz, khex);
                        ctx->pfn_destroy_pbin(ctx->device, bins[b], NULL);
                    }
                }
                free(bins);
            }
            if (ctx->pfn_release_pbin) {
                VkReleaseCapturedPipelineDataInfoKHR ri;
                memset(&ri, 0, sizeof(ri));
                ri.sType = VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR;
                ri.pipeline = pipe;
                ctx->pfn_release_pbin(ctx->device, &ri, NULL);
            }
        }
    }
    fprintf(mfp, "]\n    }");
    return true;
}

static bool run_capture_graphics(const VkCtx *ctx, const GfxEnv *env, int gfx_spv_fd, int out_fd) {
    int mfd = openat(out_fd, "graphics_capture_manifest.json",
                     O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (mfd < 0) return false;
    FILE *mfp = fdopen(mfd, "wb");
    if (!mfp) {
        close(mfd);
        return false;
    }

    char uuid_hex[VK_UUID_SIZE * 2 + 1];
    freepvr_bytes_to_hex(ctx->props.pipelineCacheUUID, VK_UUID_SIZE, uuid_hex);
    fprintf(mfp, "{\n  \"schema_version\": 1,\n  \"device\": {\n    \"device_name\": ");
    freepvr_json_escape_fputs(mfp, ctx->props.deviceName);
    fprintf(mfp, ",\n    \"vendor_id\": \"0x%04x\",\n    \"device_id\": \"0x%04x\",\n",
            ctx->props.vendorID, ctx->props.deviceID);
    fprintf(mfp, "    \"api_version\": \"%u.%u.%u\",\n    \"driver_version\": \"0x%08x\",\n",
            VK_API_VERSION_MAJOR(ctx->props.apiVersion),
            VK_API_VERSION_MINOR(ctx->props.apiVersion),
            VK_API_VERSION_PATCH(ctx->props.apiVersion),
            ctx->props.driverVersion);
    fprintf(mfp, "    \"driver_name\": ");
    freepvr_json_escape_fputs(mfp, ctx->driver_props.driverName);
    fprintf(mfp, ",\n    \"driver_info\": ");
    freepvr_json_escape_fputs(mfp, ctx->driver_props.driverInfo);
    fprintf(mfp, ",\n    \"pipeline_cache_uuid\": \"%s\",\n    \"subgroup_size\": %u,\n",
            uuid_hex, ctx->subgroup_props.subgroupSize);
    fprintf(mfp, "    \"has_pipeline_binary\": %s,\n    \"pipeline_binary_compressed_data\": %s\n  },\n",
            ctx->has_pipe_binary ? "true" : "false", ctx->pipe_binary_compressed ? "true" : "false");
    fprintf(mfp, "  \"pipelines\": [\n");

    size_t n_pairs = sizeof(GFX_PAIRS) / sizeof(GFX_PAIRS[0]);
    size_t n_twins = sizeof(GFX_STATE_TWINS) / sizeof(GFX_STATE_TWINS[0]);
    int ok_cnt = 0;
    bool first = true;

    for (size_t i = 0; i < n_pairs; ++i) {
        const GfxPairDef *def = &GFX_PAIRS[i];
        char vfile[128], ffile[128];
        if (!freepvr_format_confined_component(vfile, sizeof(vfile), "%s.vert.spv", def->name) ||
            !freepvr_format_confined_component(ffile, sizeof(ffile), "%s.frag.spv", def->name)) {
            continue;
        }
        VkShaderModule vs = load_shader_module(ctx, gfx_spv_fd, vfile);
        VkShaderModule fs = load_shader_module(ctx, gfx_spv_fd, ffile);
        VkPipelineCacheCreateInfo pcci;
        memset(&pcci, 0, sizeof(pcci));
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        VkPipelineCache cache = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkRenderPass rp = env->rp_rgba8;
        uint32_t subpass = 0;
        if (def->subpass_mode == 1u) rp = env->rp_mrt2;
        else if (def->subpass_mode == 2u) { rp = env->rp_subpass; subpass = 1u; }
        else if (def->subpass_mode == 3u) rp = env->rp_depth_stencil;

        if (!first) fprintf(mfp, ",\n");
        first = false;

        if (vs && fs && vkCreatePipelineCache(ctx->device, &pcci, NULL, &cache) == VK_SUCCESS &&
            build_gfx_pipeline(ctx, env, cache, vs, fs, rp, subpass, def->color_attachments,
                               def->uses_vertex_input, NULL, 0xFFFFFFFFu, true, &pipe)) {
            dump_pipeline_artifacts(ctx, out_fd, mfp, def->name, "shader_pair", cache, pipe);
            ++ok_cnt;
        } else {
            fprintf(mfp, "    {\"name\": ");
            freepvr_json_escape_fputs(mfp, def->name);
            fprintf(mfp, ", \"kind\": \"shader_pair\", \"status\": \"ERROR\"}");
        }
        if (pipe) vkDestroyPipeline(ctx->device, pipe, NULL);
        if (cache) vkDestroyPipelineCache(ctx->device, cache, NULL);
        if (vs) vkDestroyShaderModule(ctx->device, vs, NULL);
        if (fs) vkDestroyShaderModule(ctx->device, fs, NULL);
    }

    VkShaderModule base_vs = load_shader_module(ctx, gfx_spv_fd, "g01_varying_linear.vert.spv");
    VkShaderModule base_fs = load_shader_module(ctx, gfx_spv_fd, "g01_varying_linear.frag.spv");
    for (size_t i = 0; i < n_twins; ++i) {
        const GfxStateTwinDef *st = &GFX_STATE_TWINS[i];
        VkPipelineCacheCreateInfo pcci;
        memset(&pcci, 0, sizeof(pcci));
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        VkPipelineCache cache = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        VkRenderPass rp = env->rp_rgba8;
        if (st->depth_test) rp = env->rp_depth_stencil;
        else if (st->samples == VK_SAMPLE_COUNT_4_BIT) rp = env->rp_msaa4;
        else if (st->use_rgba16f) rp = env->rp_rgba16f;

        if (!first) fprintf(mfp, ",\n");
        first = false;

        if (base_vs && base_fs && vkCreatePipelineCache(ctx->device, &pcci, NULL, &cache) == VK_SUCCESS &&
            build_gfx_pipeline(ctx, env, cache, base_vs, base_fs, rp, 0, 1u, false, st,
                               (st->samples == VK_SAMPLE_COUNT_4_BIT) ? 0x5u : 0xFFFFFFFFu,
                               true, &pipe)) {
            dump_pipeline_artifacts(ctx, out_fd, mfp, st->name, "state_twin", cache, pipe);
            ++ok_cnt;
        } else {
            fprintf(mfp, "    {\"name\": ");
            freepvr_json_escape_fputs(mfp, st->name);
            fprintf(mfp, ", \"kind\": \"state_twin\", \"status\": \"ERROR\"}");
        }
        if (pipe) vkDestroyPipeline(ctx->device, pipe, NULL);
        if (cache) vkDestroyPipelineCache(ctx->device, cache, NULL);
    }
    if (base_vs) vkDestroyShaderModule(ctx->device, base_vs, NULL);
    if (base_fs) vkDestroyShaderModule(ctx->device, base_fs, NULL);

    fprintf(mfp, "\n  ]\n}\n");
    bool flushed = (fclose(mfp) == 0);
    fprintf(stderr, "[ok] Captured %d/%zu graphics pipelines -> graphics_capture_manifest.json\n",
            ok_cnt, n_pairs + n_twins);
    return flushed && ok_cnt == (int)(n_pairs + n_twins);
}

/* ---- Live Compute GPU Execution Helpers ---- */

typedef struct {
    uint32_t in_a[256];
    uint32_t in_b[256];
    uint32_t in_c[256];
    uint32_t out_v[256];
} ProbeSsboLayout;

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkDescriptorPool dpool;
    VkDescriptorSet dset;
    GpuBuf ssbo;
    GpuBuf indirect_buf;
    GpuBuf bda_src;
    GpuBuf bda_dst;
} ComputeEnv;

static bool init_compute_env(const VkCtx *ctx, ComputeEnv *ce) {
    memset(ce, 0, sizeof(*ce));
    VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dsl_ci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 1, &b};
    if (vkCreateDescriptorSetLayout(ctx->device, &dsl_ci, NULL, &ce->dsl) != VK_SUCCESS) return false;

    VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo pl_ci = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &ce->dsl, 1, &pc};
    if (vkCreatePipelineLayout(ctx->device, &pl_ci, NULL, &ce->pl) != VK_SUCCESS) return false;

    VkDescriptorPoolSize psz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dp_ci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 1, &psz};
    if (vkCreateDescriptorPool(ctx->device, &dp_ci, NULL, &ce->dpool) != VK_SUCCESS) return false;

    VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, ce->dpool, 1, &ce->dsl};
    if (vkAllocateDescriptorSets(ctx->device, &dsai, &ce->dset) != VK_SUCCESS) return false;

    const VkMemoryPropertyFlags host_m = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!create_gpu_buf(ctx, 8192U, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_m, false, &ce->ssbo) ||
        !create_gpu_buf(ctx, 32, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, host_m, false, &ce->indirect_buf)) {
        return false;
    }

    if (ctx->bda) {
        VkBufferUsageFlags bda_u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (!create_gpu_buf(ctx, 2048, bda_u, host_m, true, &ce->bda_src) ||
            !create_gpu_buf(ctx, 2048, bda_u, host_m, true, &ce->bda_dst)) {
            return false;
        }
    }

    VkDescriptorBufferInfo dbi = {ce->ssbo.buf, 0, 8192U};
    VkWriteDescriptorSet wds;
    memset(&wds, 0, sizeof(wds));
    wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds.dstSet = ce->dset;
    wds.dstBinding = 0;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wds.pBufferInfo = &dbi;
    vkUpdateDescriptorSets(ctx->device, 1, &wds, 0, NULL);
    return true;
}

static void destroy_compute_env(const VkCtx *ctx, ComputeEnv *ce) {
    destroy_gpu_buf(ctx, &ce->ssbo);
    destroy_gpu_buf(ctx, &ce->indirect_buf);
    destroy_gpu_buf(ctx, &ce->bda_src);
    destroy_gpu_buf(ctx, &ce->bda_dst);
    if (ce->dpool) vkDestroyDescriptorPool(ctx->device, ce->dpool, NULL);
    if (ce->pl) vkDestroyPipelineLayout(ctx->device, ce->pl, NULL);
    if (ce->dsl) vkDestroyDescriptorSetLayout(ctx->device, ce->dsl, NULL);
    memset(ce, 0, sizeof(*ce));
}

static bool dispatch_compute_probe(const VkCtx *ctx, const ComputeEnv *ce, int spv_fd,
                                   const char *probe_name, uint32_t gx, uint32_t gy, uint32_t gz,
                                   bool use_indirect, const uint64_t pc_addrs[2]) {
    char fname[128];
    if (!freepvr_format_confined_component(fname, sizeof(fname), "%s.spv", probe_name)) return false;
    VkShaderModule sm = load_shader_module(ctx, spv_fd, fname);
    if (!sm) return false;

    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = ce->pl;

    VkPipeline pipe = VK_NULL_HANDLE;
    bool ok = (vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe) == VK_SUCCESS);
    if (ok) {
        VkCommandBuffer cmd = begin_cmd(ctx);
        if (cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ce->pl, 0, 1, &ce->dset, 0, NULL);
            if (pc_addrs) {
                vkCmdPushConstants(cmd, ce->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc_addrs);
            }
            if (use_indirect) {
                uint32_t *ind = (uint32_t *)ce->indirect_buf.mapped;
                ind[0] = gx; ind[1] = gy; ind[2] = gz;
                vkCmdDispatchIndirect(cmd, ce->indirect_buf.buf, 0);
            } else {
                vkCmdDispatch(cmd, gx, gy, gz);
            }
            ok = submit_wait_cmd(ctx, cmd);
        } else {
            ok = false;
        }
    }
    if (pipe) vkDestroyPipeline(ctx->device, pipe, NULL);
    vkDestroyShaderModule(ctx->device, sm, NULL);
    return ok;
}

static void record_res(HwTestResult *arr, size_t *cnt, size_t cap, const char *name,
                       bool ok, bool skip, uint32_t csum, const char *detail) {
    if (*cnt >= cap) return;
    HwTestResult *r = &arr[(*cnt)++];
    snprintf(r->name, sizeof(r->name), "%s", name);
    snprintf(r->status, sizeof(r->status), "%s", skip ? "SKIP" : (ok ? "PASS" : "FAIL"));
    snprintf(r->detail, sizeof(r->detail), "%s", detail);
    r->checksum = csum;
    fprintf(stderr, "[hw] %-34s -> %s (%s)\n", r->name, r->status, r->detail);
}

static void run_compute_hw_suite(const VkCtx *ctx, const ComputeEnv *ce, int spv_fd,
                                 HwTestResult *results, size_t *rcnt, size_t cap) {
    ProbeSsboLayout *buf = (ProbeSsboLayout *)ce->ssbo.mapped;

    /* 1. INT ALU: 04_iadd32, 05_isub32, 06_imul32, 07_imad32, 46_int_umin_umax, 47_int_icmp_lt_s32 */
    {
        const char *probes[] = {"04_iadd32", "05_isub32", "06_imul32", "07_imad32", "46_int_umin_umax", "47_int_icmp_lt_s32"};
        bool ok = true;
        uint32_t acc_csum = 0;
        for (int p = 0; p < 6 && ok; ++p) {
            memset(buf, 0, sizeof(*buf));
            for (uint32_t i = 0; i < 128; ++i) {
                buf->in_a[i] = (p == 5 && (i & 1u)) ? (uint32_t)(-100 - (int32_t)i) : (1000u + i * 7u);
                buf->in_b[i] = 50u + i * 11u;
                buf->in_c[i] = 0x1000u + i * 13u;
            }
            if (!dispatch_compute_probe(ctx, ce, spv_fd, probes[p], 1, 1, 1, false, NULL)) { ok = false; break; }
            for (uint32_t i = 0; i < 128; ++i) {
                uint32_t a = buf->in_a[i], b = buf->in_b[i], c = buf->in_c[i], exp = 0;
                if (p == 0) exp = a + b;
                else if (p == 1) exp = a - b;
                else if (p == 2) exp = a * b;
                else if (p == 3) exp = a * b + c;
                else if (p == 4) exp = (a < b ? a : b) ^ (a > c ? a : c);
                else exp = ((int32_t)a < (int32_t)b) ? c : a;
                if (buf->out_v[i] != exp) { ok = false; break; }
            }
            acc_csum ^= fnv1a_u32(buf->out_v, 128 * sizeof(uint32_t));
        }
        record_res(results, rcnt, cap, "hw_compute_int_alu", ok, false, acc_csum,
                   "6 INT probes x 128 lanes bit-exact");
    }

    /* 2. FP ALU & Pack/Unpack: 08..11, 40, 41, 42 */
    {
        const char *probes[] = {"08_fadd32", "09_fmul32", "10_fma32", "11_fadd32_neg_abs", "40_fop_fcomp_sel", "41_mov_pck_unpck_f16", "42_mov_pck_unpck_unorm8"};
        bool ok = true;
        uint32_t acc_csum = 0;
        for (int p = 0; p < 7 && ok; ++p) {
            memset(buf, 0, sizeof(*buf));
            for (uint32_t i = 0; i < 128; ++i) {
                if (p < 5) {
                    float fa = ((i & 1u) ? -1.0f : 1.0f) * (1.5f + (float)i * 0.25f);
                    float fb = -0.5f - (float)(i % 13u) * 0.25f;
                    float fc = 3.25f + (float)i * 0.125f;
                    memcpy(&buf->in_a[i], &fa, 4);
                    memcpy(&buf->in_b[i], &fb, 4);
                    memcpy(&buf->in_c[i], &fc, 4);
                } else if (p == 5) {
                    float ha0 = 0.5f + (float)(i % 7u) * 0.25f;
                    float ha1 = 1.0f + (float)(i % 5u) * 0.5f;
                    float hb0 = 0.25f, hb1 = 0.5f;
                    buf->in_a[i] = (uint32_t)f32_to_f16_simple(ha0) | ((uint32_t)f32_to_f16_simple(ha1) << 16);
                    buf->in_b[i] = (uint32_t)f32_to_f16_simple(hb0) | ((uint32_t)f32_to_f16_simple(hb1) << 16);
                } else {
                    buf->in_a[i] = 0x4080C0FFu ^ ((i & 15u) * 0x02020202u);
                }
            }
            if (!dispatch_compute_probe(ctx, ce, spv_fd, probes[p], 1, 1, 1, false, NULL)) { ok = false; break; }
            for (uint32_t i = 0; i < 128; ++i) {
                if (p < 5) {
                    float fa, fb, fc, got;
                    memcpy(&fa, &buf->in_a[i], 4);
                    memcpy(&fb, &buf->in_b[i], 4);
                    memcpy(&fc, &buf->in_c[i], 4);
                    memcpy(&got, &buf->out_v[i], 4);
                    float exp = 0.0f;
                    if (p == 0) exp = fa + fb;
                    else if (p == 1) exp = fa * fb;
                    else if (p == 2) exp = fa * fb + fc;
                    else if (p == 3) exp = (-fa) + fabsf(fb);
                    else exp = (fa < fb) ? fc : fa;
                    if (!isfinite(got) || fabsf(got - exp) > 1e-4f * (1.0f + fabsf(exp))) { ok = false; break; }
                } else if (p == 5) {
                    float ha0 = 0.5f + (float)(i % 7u) * 0.25f + 0.25f;
                    float ha1 = 1.0f + (float)(i % 5u) * 0.5f + 0.5f;
                    uint32_t exp = (uint32_t)f32_to_f16_simple(ha0) | ((uint32_t)f32_to_f16_simple(ha1) << 16);
                    if (buf->out_v[i] != exp) { ok = false; break; }
                } else {
                    for (unsigned b = 0; b < 4; ++b) {
                        int got_b = (int)((buf->out_v[i] >> (b * 8u)) & 0xFFu);
                        int exp_b = (int)(((buf->in_a[i] >> (b * 8u)) & 0xFFu) / 2u);
                        if (abs(got_b - exp_b) > 1) { ok = false; break; }
                    }
                    if (!ok) break;
                }
            }
            acc_csum ^= fnv1a_u32(buf->out_v, 128 * sizeof(uint32_t));
        }
        record_res(results, rcnt, cap, "hw_compute_fp_alu_pack", ok, false, acc_csum,
                   "7 FOP + F16/UNORM8 pack probes x 128 lanes");
    }

    /* 3. AF32 transcendentals: 34..39 */
    {
        const char *probes[] = {"34_af32_rcp", "35_af32_rsq", "36_af32_log2", "37_af32_exp2", "38_af32_sin", "39_af32_cos"};
        bool ok = true;
        uint32_t acc_csum = 0;
        for (int p = 0; p < 6 && ok; ++p) {
            memset(buf, 0, sizeof(*buf));
            for (uint32_t i = 0; i < 128; ++i) {
                float fa = 0.25f + (float)i * 0.02f;
                memcpy(&buf->in_a[i], &fa, 4);
            }
            if (!dispatch_compute_probe(ctx, ce, spv_fd, probes[p], 1, 1, 1, false, NULL)) { ok = false; break; }
            for (uint32_t i = 0; i < 128; ++i) {
                float fa, got;
                memcpy(&fa, &buf->in_a[i], 4);
                memcpy(&got, &buf->out_v[i], 4);
                double exp = 0.0;
                if (p == 0) exp = 1.0 / (double)fa;
                else if (p == 1) exp = 1.0 / sqrt((double)fa);
                else if (p == 2) exp = log2((double)fa);
                else if (p == 3) exp = exp2((double)fa);
                else if (p == 4) exp = sin((double)fa);
                else exp = cos((double)fa);
                if (!isfinite(got) || fabs((double)got - exp) > 1e-3 * (1.0 + fabs(exp))) { ok = false; break; }
            }
            acc_csum ^= fnv1a_u32(buf->out_v, 128 * sizeof(uint32_t));
        }
        record_res(results, rcnt, cap, "hw_compute_af32", ok, false, acc_csum,
                   "6 AF32 transcendentals (rcp/rsq/log2/exp2/sin/cos)");
    }

    /* 4. Bitwise & Bitfields: 12..17, 43..45 */
    {
        const char *probes[] = {"12_and32", "13_or32", "14_xor32", "15_shl32", "16_shr_u32", "17_shr_s32", "43_bit_ubfe", "44_bit_ibfe", "45_bit_bfi"};
        bool ok = true;
        uint32_t acc_csum = 0;
        for (int p = 0; p < 9 && ok; ++p) {
            memset(buf, 0, sizeof(*buf));
            for (uint32_t i = 0; i < 128; ++i) {
                buf->in_a[i] = 0x80F0A55Au ^ (i * 0x01010101u);
                buf->in_b[i] = (p == 5 || p == 4 || p == 3) ? (i & 15u) : (0x3C3C5A5Au + i);
                buf->in_c[i] = i;
            }
            if (!dispatch_compute_probe(ctx, ce, spv_fd, probes[p], 1, 1, 1, false, NULL)) { ok = false; break; }
            for (uint32_t i = 0; i < 128; ++i) {
                uint32_t a = buf->in_a[i], b = buf->in_b[i], c = buf->in_c[i], exp = 0;
                uint32_t sh = b & 31u;
                if (p == 0) exp = a & b;
                else if (p == 1) exp = a | b;
                else if (p == 2) exp = a ^ b;
                else if (p == 3) exp = a << sh;
                else if (p == 4) exp = a >> sh;
                else if (p == 5) exp = (uint32_t)((int32_t)a >> sh);
                else if (p == 6 || p == 7) {
                    uint32_t off = b & 15u, bits = (c & 7u) + 1u;
                    uint32_t mask = (1u << bits) - 1u;
                    uint32_t val = (a >> off) & mask;
                    if (p == 7 && (val & (1u << (bits - 1u)))) val |= ~mask;
                    exp = val;
                } else {
                    uint32_t off = c & 15u, mask = 0xFFu << off;
                    exp = (a & ~mask) | ((b & 0xFFu) << off);
                }
                if (buf->out_v[i] != exp) { ok = false; break; }
            }
            acc_csum ^= fnv1a_u32(buf->out_v, 128 * sizeof(uint32_t));
        }
        record_res(results, rcnt, cap, "hw_compute_bitwise_bitfield", ok, false, acc_csum,
                   "9 BIT probes (logic/shifts/ubfe/ibfe/bfi) bit-exact");
    }

    /* 5. Control flow (COND, BR, loop): 18..20 */
    {
        const char *probes[] = {"18_cmp_eq_sel", "19_branch_if_else", "20_loop_4"};
        bool ok = true;
        uint32_t acc_csum = 0;
        for (int p = 0; p < 3 && ok; ++p) {
            memset(buf, 0, sizeof(*buf));
            for (uint32_t i = 0; i < 128; ++i) {
                buf->in_a[i] = 10u + i;
                buf->in_b[i] = (p == 0 && (i % 3u == 0u)) ? buf->in_a[i] : (20u + i * 3u);
                buf->in_c[i] = (p == 2) ? i : (0x9000u + i);
            }
            if (!dispatch_compute_probe(ctx, ce, spv_fd, probes[p], 1, 1, 1, false, NULL)) { ok = false; break; }
            for (uint32_t i = 0; i < 128; ++i) {
                uint32_t a = buf->in_a[i], b = buf->in_b[i], c = buf->in_c[i], exp = 0;
                if (p == 0) exp = (a == b) ? c : a;
                else if (p == 1) exp = ((a & 1u) != 0u) ? (a * b + 3u) : ((a ^ b) - 7u);
                else {
                    exp = a;
                    uint32_t n = (c & 3u) + 1u;
                    for (uint32_t k = 0; k < n; ++k) exp = exp * 1664525u + b;
                }
                if (buf->out_v[i] != exp) { ok = false; break; }
            }
            acc_csum ^= fnv1a_u32(buf->out_v, 128 * sizeof(uint32_t));
        }
        record_res(results, rcnt, cap, "hw_compute_control_flow", ok, false, acc_csum,
                   "csel + divergent if/else + dynamic loop bit-exact");
    }

    /* 6. Shared memory + barriers: 21_barrier_shared, 50_dma_membarrier */
    {
        bool ok = true;
        uint32_t csum = 0;
        memset(buf, 0, sizeof(*buf));
        for (uint32_t i = 0; i < 128; ++i) {
            buf->in_a[i] = 0x55000000u | i;
            buf->in_b[i] = 0x00FF0000u | (i * 3u);
        }
        if (!dispatch_compute_probe(ctx, ce, spv_fd, "21_barrier_shared", 1, 1, 1, false, NULL)) ok = false;
        for (uint32_t i = 0; i < 128 && ok; ++i) {
            if (buf->out_v[i] != buf->in_a[127u - i]) ok = false;
        }
        csum ^= fnv1a_u32(buf->out_v, 128 * sizeof(uint32_t));
        memset(buf->out_v, 0, sizeof(buf->out_v));
        if (ok && dispatch_compute_probe(ctx, ce, spv_fd, "50_dma_membarrier", 1, 1, 1, false, NULL)) {
            for (uint32_t i = 0; i < 128; ++i) {
                if (buf->out_v[i] != ((buf->in_a[i] + 1u) ^ buf->in_b[i])) { ok = false; break; }
            }
            csum ^= fnv1a_u32(buf->out_v, 128 * sizeof(uint32_t));
        } else {
            ok = false;
        }
        record_res(results, rcnt, cap, "hw_compute_shared_mem_barrier", ok, false, csum,
                   "CS shared-mem reverse + WGBARRIER + memoryBarrierBuffer");
    }

    /* 7. DMA bursts + Atomics + 64-bit BDA */
    {
        bool ok = true;
        uint32_t csum = 0;
        const char *bursts[] = {"03a_mov_ssbo_1dw", "03b_mov_ssbo_2dw", "03c_mov_ssbo_4dw"};
        for (int p = 0; p < 3 && ok; ++p) {
            memset(buf, 0, 8192U);
            uint32_t *raw = (uint32_t *)buf;
            uint32_t init_n = (p == 2) ? 512u : 256u;
            for (uint32_t i = 0; i < init_n; ++i) raw[i] = 0xCAFE0000u | i;
            if (!dispatch_compute_probe(ctx, ce, spv_fd, bursts[p], 1, 1, 1, false, NULL)) {
                fprintf(stderr, "  [diag] burst %s dispatch failed\n", bursts[p]);
                ok = false;
                break;
            }
            if (p == 0) {
                for (uint32_t i = 0; i < 128; ++i) if (buf->out_v[i] != buf->in_a[i]) { ok = false; break; }
            } else if (p == 1) {
                for (uint32_t i = 0; i < 256; ++i) if (raw[512 + i] != raw[i]) { ok = false; break; }
            } else {
                for (uint32_t i = 0; i < 512; ++i) if (raw[1024 + i] != raw[i]) { ok = false; break; }
            }
            if (!ok) fprintf(stderr, "  [diag] burst %s mismatch\n", bursts[p]);
            csum ^= fnv1a_u32(raw + (p == 2 ? 1024 : (p == 1 ? 512 : 768)), 64);
        }

        /* atomicAdd & atomicMax */
        memset(buf, 0, sizeof(*buf));
        for (uint32_t i = 0; i < 128; ++i) buf->in_a[i] = i + 1u;
        if (!dispatch_compute_probe(ctx, ce, spv_fd, "22_atomic_add_ssbo", 1, 1, 1, false, NULL) ||
            buf->out_v[0] != 8256u) ok = false;

        memset(buf, 0, sizeof(*buf));
        uint32_t exp_max = 0;
        for (uint32_t i = 0; i < 128; ++i) {
            buf->in_a[i] = (i * 17u) ^ 0x100u;
            if (buf->in_a[i] > exp_max) exp_max = buf->in_a[i];
        }
        if (!dispatch_compute_probe(ctx, ce, spv_fd, "23_atomic_max_ssbo", 1, 1, 1, false, NULL) ||
            buf->out_v[0] != exp_max) ok = false;

        /* atomicAnd / Or / Xor & Xchg / CompSwap */
        memset(buf, 0, sizeof(*buf));
        buf->out_v[0] = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < 128; ++i) {
            buf->in_a[i] = ~(1u << (i & 15u));
            buf->in_b[i] = 1u << (i & 31u);
            buf->in_c[i] = 0x12345678u;
        }
        if (!dispatch_compute_probe(ctx, ce, spv_fd, "48_atomic_and_or_xor", 1, 1, 1, false, NULL) ||
            buf->out_v[0] != 0xFFFF0000u || buf->out_v[1] != 0xFFFFFFFFu || buf->out_v[2] != 0u) ok = false;

        memset(buf, 0, sizeof(*buf));
        buf->out_v[0] = 0xAAAA5555u;
        for (uint32_t i = 0; i < 128; ++i) {
            buf->in_a[i] = 0x70000000u | i;
            buf->in_b[i] = 0x90000000u | i;
        }
        if (!dispatch_compute_probe(ctx, ce, spv_fd, "49_atomic_xchg_cmpxchg", 1, 1, 1, false, NULL) ||
            (buf->out_v[0] >> 8) != 0x700000u || (buf->out_v[1] >> 8) != 0x900000u) ok = false;
        csum ^= buf->out_v[0] ^ buf->out_v[1];

        /* BDA u32 + u64 */
        if (ctx->bda) {
            const uint64_t addrs[2] = {ce->bda_src.dev_addr, ce->bda_dst.dev_addr};
            uint32_t *s32 = (uint32_t *)ce->bda_src.mapped;
            uint32_t *d32 = (uint32_t *)ce->bda_dst.mapped;
            for (uint32_t i = 0; i < 256; ++i) s32[i] = 0xB1D00000u | i;
            memset(d32, 0, 2048);
            if (!dispatch_compute_probe(ctx, ce, spv_fd, "24_bda_load_store_u32", 1, 1, 1, false, addrs)) ok = false;
            for (uint32_t i = 0; i < 128 && ok; ++i) if (d32[i] != s32[i]) ok = false;

            uint64_t *s64 = (uint64_t *)ce->bda_src.mapped;
            uint64_t *d64 = (uint64_t *)ce->bda_dst.mapped;
            for (uint32_t i = 0; i < 128; ++i) s64[i] = 0xF00D123400000000ULL | i;
            memset(d64, 0, 2048);
            if (!dispatch_compute_probe(ctx, ce, spv_fd, "25_bda_load_store_u64", 1, 1, 1, false, addrs)) ok = false;
            for (uint32_t i = 0; i < 128 && ok; ++i) if (d64[i] != s64[i]) ok = false;
            csum ^= fnv1a_u32(d64, 128 * sizeof(uint64_t));
        }
        record_res(results, rcnt, cap, "hw_compute_dma_atomics_bda", ok, false, csum,
                   "DMA 1/2/4dw + 7 atomics + BDA u32/u64 bit-exact");
    }

    /* 8. SR_WG_ID_X/Y/Z + vkCmdDispatchIndirect */
    {
        bool ok = true;
        uint32_t csum = 0;
        for (int ind = 0; ind < 2 && ok; ++ind) {
            memset(buf, 0, sizeof(*buf));
            if (!dispatch_compute_probe(ctx, ce, spv_fd, "51_sr_wgid_xyz", 2, 2, 2, ind == 1, NULL)) { ok = false; break; }
            for (uint32_t wz = 0; wz < 2 && ok; ++wz) {
                for (uint32_t wy = 0; wy < 2 && ok; ++wy) {
                    for (uint32_t wx = 0; wx < 2 && ok; ++wx) {
                        uint32_t wid = (wz << 2) | (wy << 1) | wx;
                        for (uint32_t lid = 0; lid < 32; ++lid) {
                            uint32_t exp = (wx << 20) | (wy << 12) | (wz << 8) | lid;
                            if (buf->out_v[(wid << 5) | lid] != exp) { ok = false; break; }
                        }
                    }
                }
            }
            csum = (csum * 16777619u) ^ fnv1a_u32(buf->out_v, 256 * sizeof(uint32_t));
        }
        record_res(results, rcnt, cap, "hw_compute_sr_wgid_indirect", ok, false, csum,
                   "3D workgroup (2,2,2) direct + vkCmdDispatchIndirect");
    }

    /* 9. 128-wide Subgroup operations */
    {
        bool ok = true;
        uint32_t csum = 2166136261u;
        memset(buf, 0, sizeof(*buf));
        if (!dispatch_compute_probe(ctx, ce, spv_fd, "26_subgroup_id_128", 1, 1, 1, false, NULL)) ok = false;
        for (uint32_t i = 0; i < 128 && ok; ++i) if (buf->out_v[i] != i) ok = false;
        csum = (csum * 16777619u) ^ fnv1a_u32(buf->out_v, 128 * sizeof(uint32_t));

        memset(buf, 0, sizeof(*buf));
        for (uint32_t i = 0; i < 128; ++i) buf->in_a[i] = (i == 0 || (i & 1u) != 0u) ? 1u : 0u;
        if (!dispatch_compute_probe(ctx, ce, spv_fd, "27_subgroup_ballot_128", 1, 1, 1, false, NULL) ||
            buf->out_v[0] != 1u || buf->out_v[32] != 1u || buf->out_v[64] != 1u || buf->out_v[96] != 1u) ok = false;
        csum = (csum * 16777619u) ^ fnv1a_u32(buf->out_v, 4 * sizeof(uint32_t));

        memset(buf, 0, sizeof(*buf));
        for (uint32_t i = 0; i < 128; ++i) buf->in_a[i] = i + 1u;
        if (!dispatch_compute_probe(ctx, ce, spv_fd, "28_subgroup_add_128", 1, 1, 1, false, NULL)) ok = false;
        for (uint32_t i = 0; i < 128 && ok; ++i) if (buf->out_v[i] != 8256u) ok = false;
        csum = (csum * 16777619u) ^ fnv1a_u32(buf->out_v, 128 * sizeof(uint32_t));

        const char *shuf[2] = {"29_subgroup_shuffle_128", "31_subgroup_shuffle_xor_128"};
        for (int s = 0; s < 2 && ok; ++s) {
            memset(buf, 0, sizeof(*buf));
            for (uint32_t i = 0; i < 128; ++i) buf->in_a[i] = 0x2000u + i;
            if (!dispatch_compute_probe(ctx, ce, spv_fd, shuf[s], 1, 1, 1, false, NULL)) { ok = false; break; }
            for (uint32_t i = 0; i < 128; ++i) {
                if (buf->out_v[i] != (0x2000u + (i ^ 1u))) { ok = false; break; }
            }
            csum = (csum * 16777619u) ^ fnv1a_u32(buf->out_v, 128 * sizeof(uint32_t));
        }
        record_res(results, rcnt, cap, "hw_compute_subgroup_128", ok, false, csum,
                   "128-wide laneID + ballot + add + shuffle/xor");
    }

    /* 10. DOT8 */
    if (!ctx->dot8) {
        record_res(results, rcnt, cap, "hw_compute_dot8", true, true, 0u,
                   "shaderIntegerDotProduct not advertised");
    } else {
        memset(buf, 0, sizeof(*buf));
        for (uint32_t i = 0; i < 128; ++i) {
            buf->in_a[i] = 0x04030201u + i;
            buf->in_b[i] = 0x02040608u;
            buf->in_c[i] = (i == 127u) ? 0xFFFFFFF0u : (100u + i);
        }
        bool ok = dispatch_compute_probe(ctx, ce, spv_fd, "52_dot8_u8_pack", 1, 1, 1, false, NULL);
        for (uint32_t i = 0; i < 128 && ok; ++i) {
            uint32_t exp = dot4x8_acc_sat_u32(buf->in_a[i], buf->in_b[i], buf->in_c[i]);
            if (buf->out_v[i] != exp) ok = false;
        }
        uint32_t csum = fnv1a_u32(buf->out_v, 128 * sizeof(uint32_t));
        record_res(results, rcnt, cap, "hw_compute_dot8", ok, false, csum,
                   "dotPacked4x8AccSatEXT x 128 lanes bit-exact");
    }
}

/* ---- Live Graphics 3D Offscreen Render-Pass Helpers ---- */

static bool readback_img(const VkCtx *ctx, VkImage img, VkFormat fmt, uint32_t w, uint32_t h,
                         const GpuBuf *staging) {
    (void)fmt;
    VkCommandBuffer cmd = begin_cmd(ctx);
    if (!cmd) return false;
    VkBufferImageCopy rgn;
    memset(&rgn, 0, sizeof(rgn));
    rgn.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    rgn.imageSubresource.layerCount = 1;
    rgn.imageExtent.width = w;
    rgn.imageExtent.height = h;
    rgn.imageExtent.depth = 1;
    vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging->buf, 1, &rgn);
    return submit_wait_cmd(ctx, cmd);
}

static VkFramebuffer make_fb(const VkCtx *ctx, VkRenderPass rp, const VkImageView *views, uint32_t cnt) {
    VkFramebufferCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fci.renderPass = rp;
    fci.attachmentCount = cnt;
    fci.pAttachments = views;
    fci.width = GFX_DIM;
    fci.height = GFX_DIM;
    fci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (vkCreateFramebuffer(ctx->device, &fci, NULL, &fb) != VK_SUCCESS) return VK_NULL_HANDLE;
    return fb;
}

static void set_dyn_vp_sc(VkCommandBuffer cmd, int32_t sx, int32_t sy, uint32_t sw, uint32_t sh) {
    VkViewport vp = {0.0f, 0.0f, (float)GFX_DIM, (float)GFX_DIM, 0.0f, 1.0f};
    VkRect2D sc = {{sx, sy}, {sw, sh}};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
}

/* [V-PROBE] and [V-HW] use the same stock pipeline handles. One point per
 * pixel; the first integer channel checks input transport and coverage. */
static bool run_af32_sqrt(const VkCtx *ctx, const GfxEnv *env, int spv_fd, int out_fd) {
    static const struct { const char *id, *vs, *fs; } twins[] = {
        {"af32_vs_rsq",  "af32_rsq.vert.spv",  "af32_pass.frag.spv"},
        {"af32_vs_log2", "af32_log2.vert.spv", "af32_pass.frag.spv"},
        {"af32_vs_sqrt", "af32_sqrt.vert.spv", "af32_pass.frag.spv"},
        {"af32_fs_sqrt", "af32_pass.vert.spv", "af32_sqrt.frag.spv"},
    };
    static const uint32_t edges[] = {
        0, 0x80000000, 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x3e800000,
        0x1e3ce508, 0x60ad78ec, 0x00800000, 0x000116c2, 0xbf800000, 0x7f800000,
        0x7fc00000, 1, 0x007fffff,
    };
    enum { N = GFX_DIM * GFX_DIM };
    const VkFormat fmt = VK_FORMAT_R32G32_UINT;
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const GfxStateTwinDef state = {.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST, .samples = VK_SAMPLE_COUNT_1_BIT};
    GpuImg color = {0};
    GpuBuf vertices = {0}, staging = {0};
    VkRenderPass rp = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    uint32_t results[2][N];
    bool ok = false;
    int fd = openat(out_fd, "af32.json", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    FILE *fp = fdopen(fd, "w");
    if (!fp) { close(fd); return false; }
    if (!create_single_color_rp(ctx, fmt, VK_SAMPLE_COUNT_1_BIT, false, VK_ATTACHMENT_LOAD_OP_CLEAR,
                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, &rp) ||
        !create_gpu_img(ctx, GFX_DIM, GFX_DIM, 1, VK_SAMPLE_COUNT_1_BIT, fmt,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT, &color) ||
        !create_gpu_buf(ctx, N * 6 * sizeof(float), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host, false, &vertices) ||
        !create_gpu_buf(ctx, N * 2 * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, false, &staging))
        goto done;
    fb = make_fb(ctx, rp, &color.view, 1);
    if (!fb) goto done;
    uint32_t *v = vertices.mapped;
    memset(v, 0, vertices.size);
    uint32_t seed = 29;
    for (unsigned i = 0; i < N; ++i) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        v[6*i] = i < sizeof(edges)/sizeof(edges[0]) ? edges[i] :
                 (((1u + i % 254u) << 23) | (seed & 0x7fffffu));
    }
    fputs("{\"device\":", fp);
    freepvr_json_escape_fputs(fp, ctx->props.deviceName);
    fputs(",\"driver\":", fp);
    freepvr_json_escape_fputs(fp, ctx->driver_props.driverInfo);
    fputs(",\"pipelines\":[", fp);
    for (unsigned t = 0; t < sizeof(twins)/sizeof(twins[0]); ++t) {
        VkShaderModule vs = load_shader_module(ctx, spv_fd, twins[t].vs);
        VkShaderModule fs = load_shader_module(ctx, spv_fd, twins[t].fs);
        VkPipelineCacheCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        VkPipelineCache cache = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        bool built = vs && fs && vkCreatePipelineCache(ctx->device, &ci, NULL, &cache) == VK_SUCCESS &&
                     build_gfx_pipeline(ctx, env, cache, vs, fs, rp, 0, 1, true, &state, ~0u, true, &pipe);
        if (t) fputc(',', fp);
        if (built) dump_pipeline_artifacts(ctx, out_fd, fp, twins[t].id, "shader_pair", cache, pipe);
        vkDestroyPipelineCache(ctx->device, cache, NULL);
        vkDestroyShaderModule(ctx->device, vs, NULL);
        vkDestroyShaderModule(ctx->device, fs, NULL);
        if (!built) goto done;
        if (t < 2) { vkDestroyPipeline(ctx->device, pipe, NULL); continue; }
        VkCommandBuffer cmd = begin_cmd(ctx);
        if (!cmd) { vkDestroyPipeline(ctx->device, pipe, NULL); goto done; }
        VkClearValue clear = {.color.uint32 = {0xffffffffu, 0xffffffffu}};
        VkRenderPassBeginInfo pass = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, rp, fb,
                                      {{0, 0}, {GFX_DIM, GFX_DIM}}, 1, &clear};
        vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);
        set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        VkDeviceSize offset = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &vertices.buf, &offset);
        vkCmdDraw(cmd, N, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
        cmd_img_barrier(cmd, color.img, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        bool submitted = submit_wait_cmd(ctx, cmd);
        vkDestroyPipeline(ctx->device, pipe, NULL);
        if (!submitted || !readback_img(ctx, color.img, fmt, GFX_DIM, GFX_DIM, &staging)) goto done;
        const uint32_t *pixels = staging.mapped;
        for (unsigned i = 0; i < N; ++i) {
            if (pixels[2*i] != v[6*i]) {
                fprintf(stderr, "%s input %u: %08x != %08x\n", twins[t].id, i, pixels[2*i], v[6*i]);
                goto done;
            }
            results[t-2][i] = pixels[2*i+1];
        }
    }
    fputs("],\"rows\":[\n", fp);
    for (unsigned i = 0; i < N; ++i) {
        float x;
        uint32_t ref;
        memcpy(&x, &v[6*i], sizeof(x));
        float root = sqrtf(x);
        memcpy(&ref, &root, sizeof(ref));
        fprintf(fp, "%s[%u,%u,%u,%u]\n", i ? "," : "", v[6*i], ref, results[0][i], results[1][i]);
    }
    fputs("]}\n", fp);
    ok = !ferror(fp);
done:
    vkDestroyFramebuffer(ctx->device, fb, NULL);
    vkDestroyRenderPass(ctx->device, rp, NULL);
    destroy_gpu_img(ctx, &color);
    destroy_gpu_buf(ctx, &vertices);
    destroy_gpu_buf(ctx, &staging);
    return fclose(fp) == 0 && ok;
}

static void px_rgba8(const void *mapped, uint32_t x, uint32_t y, uint8_t out[4]) {
    const uint8_t *p = (const uint8_t *)mapped + ((y * GFX_DIM + x) * 4u);
    memcpy(out, p, 4);
}

static void run_graphics_hw_suite(const VkCtx *ctx, const GfxEnv *env, int gfx_spv_fd,
                                  HwTestResult *results, size_t *rcnt, size_t cap) {
    const VkMemoryPropertyFlags host_m = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    GpuBuf staging, vbo, ibo, ind_buf, tex_stage;
    GpuImg col0, col1, ds_img, msaa_img, tex_img;
    memset(&staging, 0, sizeof(staging));
    memset(&vbo, 0, sizeof(vbo));
    memset(&ibo, 0, sizeof(ibo));
    memset(&ind_buf, 0, sizeof(ind_buf));
    memset(&tex_stage, 0, sizeof(tex_stage));
    memset(&col0, 0, sizeof(col0));
    memset(&col1, 0, sizeof(col1));
    memset(&ds_img, 0, sizeof(ds_img));
    memset(&msaa_img, 0, sizeof(msaa_img));
    memset(&tex_img, 0, sizeof(tex_img));

    const VkImageUsageFlags col_u = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
    bool init_ok =
        create_gpu_buf(ctx, GFX_DIM * GFX_DIM * 8u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_m, false, &staging) &&
        create_gpu_buf(ctx, 4096, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_m, false, &vbo) &&
        create_gpu_buf(ctx, 1024, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host_m, false, &ibo) &&
        create_gpu_buf(ctx, 256, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, host_m, false, &ind_buf) &&
        create_gpu_buf(ctx, 16384, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_m, false, &tex_stage) &&
        create_gpu_img(ctx, GFX_DIM, GFX_DIM, 1, VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM, col_u, VK_IMAGE_ASPECT_COLOR_BIT, &col0) &&
        create_gpu_img(ctx, GFX_DIM, GFX_DIM, 1, VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM, col_u, VK_IMAGE_ASPECT_COLOR_BIT, &col1) &&
        create_gpu_img(ctx, GFX_DIM, GFX_DIM, 1, VK_SAMPLE_COUNT_1_BIT, ctx->depth_fmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, &ds_img) &&
        create_gpu_img(ctx, GFX_DIM, GFX_DIM, 1, VK_SAMPLE_COUNT_4_BIT, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &msaa_img) &&
        create_gpu_img(ctx, 32, 32, 4, VK_SAMPLE_COUNT_1_BIT, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, &tex_img);

    if (!init_ok) {
        record_res(results, rcnt, cap, "hw_gfx_setup", false, false, 0u, "Failed allocating 3D offscreen targets");
        goto cleanup;
    }

    /* Prepare descriptor pool + set for sampler + subpassInput */
    VkDescriptorPoolSize dps[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
        {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1},
    };
    VkDescriptorPoolCreateInfo dpci = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 2, dps};
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkSampler smp_linear = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(ctx->device, &dpci, NULL, &dpool) != VK_SUCCESS) goto cleanup;
    VkDescriptorSetAllocateInfo dsai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dpool, 1, &env->dsl};
    if (vkAllocateDescriptorSets(ctx->device, &dsai, &dset) != VK_SUCCESS) goto cleanup;

    VkSamplerCreateInfo sci;
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 3.0f;
    if (vkCreateSampler(ctx->device, &sci, NULL, &smp_linear) != VK_SUCCESS) goto cleanup;

    /* 1. hw_gfx_vdm_draw_indexed_indirect */
    {
        /* Left CCW tri via DrawIndexed + strip cut, Right CCW tri via DrawIndirect */
        const float verts[] = {
            /* left tri (red): */ -0.9f, -0.9f, 0.9f, 0.1f, 0.1f, 1.0f,
            -0.1f, -0.9f, 0.9f, 0.1f, 0.1f, 1.0f,
            -0.5f,  0.9f, 0.9f, 0.9f, 0.1f, 1.0f,
            /* second strip tri (green, left-bottom): */ -0.9f,  0.9f, 0.1f, 0.9f, 0.1f, 1.0f,
            -0.9f,  0.1f, 0.1f, 0.9f, 0.1f, 1.0f,
            -0.6f,  0.9f, 0.1f, 0.9f, 0.1f, 1.0f,
        };
        const uint32_t idxs[] = {0u, 1u, 2u, 0xFFFFFFFFu, 3u, 4u, 5u};
        memcpy(vbo.mapped, verts, sizeof(verts));
        memcpy(ibo.mapped, idxs, sizeof(idxs));
        VkDrawIndirectCommand *ind = (VkDrawIndirectCommand *)ind_buf.mapped;
        ind->vertexCount = 3u;
        ind->instanceCount = 1u;
        ind->firstVertex = 0u;
        ind->firstInstance = 0u;

        VkShaderModule vs13 = load_shader_module(ctx, gfx_spv_fd, "g13_vs_vtx_attrib.vert.spv");
        VkShaderModule fs13 = load_shader_module(ctx, gfx_spv_fd, "g13_vs_vtx_attrib.frag.spv");
        VkShaderModule vs00 = load_shader_module(ctx, gfx_spv_fd, "g00_min_vs_fs.vert.spv");
        VkShaderModule fs00 = load_shader_module(ctx, gfx_spv_fd, "g00_min_vs_fs.frag.spv");
        GfxStateTwinDef st_strip = GFX_STATE_TWINS[3]; /* TRIANGLE_STRIP */
        VkPipeline p13 = VK_NULL_HANDLE, p00 = VK_NULL_HANDLE;
        VkFramebuffer fb = make_fb(ctx, env->rp_rgba8, &col0.view, 1);
        bool ok = vs13 && fs13 && vs00 && fs00 && fb &&
                  build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs13, fs13, env->rp_rgba8, 0, 1, true, &st_strip, 0xFFFFFFFFu, false, &p13) &&
                  build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs00, fs00, env->rp_rgba8, 0, 1, false, NULL, 0xFFFFFFFFu, false, &p00);
        if (ok) {
            VkCommandBuffer cmd = begin_cmd(ctx);
            VkClearValue clr = {.color = {.float32 = {0, 0, 0, 0}}};
            VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_rgba8, fb, {{0, 0}, {GFX_DIM, GFX_DIM}}, 1, &clr};
            vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
            VkDeviceSize voff = 0;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p00);
            vkCmdDrawIndirect(cmd, ind_buf.buf, 0, 1, sizeof(VkDrawIndirectCommand));
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p13);
            vkCmdBindVertexBuffers(cmd, 0, 1, &vbo.buf, &voff);
            vkCmdBindIndexBuffer(cmd, ibo.buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, 7, 1, 0, 0, 0);
            vkCmdEndRenderPass(cmd);
            ok = submit_wait_cmd(ctx, cmd) && readback_img(ctx, col0.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
        }
        uint8_t p_left[4] = {0}, p_strip2[4] = {0}, p_center[4] = {0}, p_corner[4] = {0};
        if (ok) {
            px_rgba8(staging.mapped, 16, 16, p_left);
            px_rgba8(staging.mapped, 5, 52, p_strip2);
            px_rgba8(staging.mapped, 32, 32, p_center);
            px_rgba8(staging.mapped, 62, 62, p_corner);
            if (!(p_left[0] > 180 && p_left[3] == 255 && p_strip2[1] > 180 && p_center[2] > 150 && p_corner[3] == 0)) ok = false;
        }
        record_res(results, rcnt, cap, "hw_gfx_vdm_draw_indexed_indirect", ok, false,
                   fnv1a_u32(staging.mapped, GFX_DIM * GFX_DIM * 4u),
                   "DrawIndexed + primRestart + DrawIndirect + VTX attrib");
        if (fb) vkDestroyFramebuffer(ctx->device, fb, NULL);
        if (p13) vkDestroyPipeline(ctx->device, p13, NULL);
        if (p00) vkDestroyPipeline(ctx->device, p00, NULL);
        if (vs13) vkDestroyShaderModule(ctx->device, vs13, NULL);
        if (fs13) vkDestroyShaderModule(ctx->device, fs13, NULL);
        if (vs00) vkDestroyShaderModule(ctx->device, vs00, NULL);
        if (fs00) vkDestroyShaderModule(ctx->device, fs00, NULL);
    }

    /* 2. hw_gfx_ppp_cull_winding: gl_FrontFacing + CULL_BACK + CULL_FRONT_CW */
    {
        /* Use g13 VS (takes vec2 pos + vec4 col) + g10 FS (gl_FragCoord + gl_FrontFacing)!
         * Left tri is CCW in NDC (-Y top in VK): (-0.9,0.5), (-0.1,0.5), (-0.5,-0.5) -> CCW?
         * In Vulkan screen space (+X right, +Y down), signed area > 0 is CW! Let's verify using CULL_NONE first and checking both triangles have opposite gl_FrontFacing! */
        const float verts[] = {
            -0.9f, -0.5f, 1,1,1,1,  -0.1f, -0.5f, 1,1,1,1,  -0.5f,  0.5f, 1,1,1,1,
             0.1f, -0.5f, 1,1,1,1,   0.5f,  0.5f, 1,1,1,1,   0.9f, -0.5f, 1,1,1,1,
        };
        memcpy(vbo.mapped, verts, sizeof(verts));
        VkShaderModule vs = load_shader_module(ctx, gfx_spv_fd, "g13_vs_vtx_attrib.vert.spv");
        VkShaderModule fs = load_shader_module(ctx, gfx_spv_fd, "g10_fs_builtins.frag.spv");
        GfxStateTwinDef st_none = GFX_STATE_TWINS[0];
        GfxStateTwinDef st_back = GFX_STATE_TWINS[1];
        VkPipeline p_none = VK_NULL_HANDLE, p_back = VK_NULL_HANDLE;
        VkFramebuffer fb = make_fb(ctx, env->rp_rgba8, &col0.view, 1);
        bool ok = vs && fs && fb &&
                  build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs, fs, env->rp_rgba8, 0, 1, true, &st_none, 0xFFFFFFFFu, false, &p_none) &&
                  build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs, fs, env->rp_rgba8, 0, 1, true, &st_back, 0xFFFFFFFFu, false, &p_back);
        uint8_t l0[4]={0}, r0[4]={0}, l1[4]={0}, r1[4]={0};
        for (int pass = 0; pass < 2 && ok; ++pass) {
            VkCommandBuffer cmd = begin_cmd(ctx);
            VkClearValue clr = {.color = {.float32 = {0, 0, 0, 0}}};
            VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_rgba8, fb, {{0, 0}, {GFX_DIM, GFX_DIM}}, 1, &clr};
            vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
            VkDeviceSize off = 0;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pass == 0 ? p_none : p_back);
            vkCmdBindVertexBuffers(cmd, 0, 1, &vbo.buf, &off);
            vkCmdDraw(cmd, 6, 1, 0, 0);
            vkCmdEndRenderPass(cmd);
            ok = submit_wait_cmd(ctx, cmd) && readback_img(ctx, col0.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
            if (ok && pass == 0) { px_rgba8(staging.mapped, 16, 32, l0); px_rgba8(staging.mapped, 48, 32, r0); }
            if (ok && pass == 1) { px_rgba8(staging.mapped, 16, 32, l1); px_rgba8(staging.mapped, 48, 32, r1); }
        }
        /* With CULL_NONE: both drawn (A==255), opposite front-facing B channels (one >200, one <20). With CULL_BACK: front-facing kept, back-facing culled (A==0)! */
        if (ok) {
            bool opp = (l0[3] == 255 && r0[3] == 255) && ((l0[2] > 200 && r0[2] < 20) || (r0[2] > 200 && l0[2] < 20));
            bool culled = (l0[2] > 200) ? (l1[3] == 255 && r1[3] == 0) : (r1[3] == 255 && l1[3] == 0);
            if (!opp || !culled) ok = false;
        }
        record_res(results, rcnt, cap, "hw_gfx_ppp_cull_winding", ok, false,
                   fnv1a_u32(staging.mapped, GFX_DIM * GFX_DIM * 4u),
                   "SR_FACE_ORIENT + SR_PIX_X/Y + PPP cull/winding");
        if (fb) vkDestroyFramebuffer(ctx->device, fb, NULL);
        if (p_none) vkDestroyPipeline(ctx->device, p_none, NULL);
        if (p_back) vkDestroyPipeline(ctx->device, p_back, NULL);
        if (vs) vkDestroyShaderModule(ctx->device, vs, NULL);
        if (fs) vkDestroyShaderModule(ctx->device, fs, NULL);
    }

    /* 3. hw_gfx_ppp_varyings_deriv: g01 linear, g02 flat, g03 noperspective, g04 dFdx/dFdy */
    {
        const char *gnames[] = {"g01_varying_linear", "g02_varying_flat", "g03_varying_noperspective", "g04_fs_derivatives"};
        bool ok = true;
        uint32_t csum = 0;
        VkFramebuffer fb = make_fb(ctx, env->rp_rgba8, &col0.view, 1);
        GfxStateTwinDef st = GFX_STATE_TWINS[3]; /* TRIANGLE_STRIP for 4-vertex quad */
        for (int k = 0; k < 4 && ok; ++k) {
            char vf[96], ff[96];
            snprintf(vf, sizeof(vf), "%s.vert.spv", gnames[k]);
            snprintf(ff, sizeof(ff), "%s.frag.spv", gnames[k]);
            VkShaderModule vs = load_shader_module(ctx, gfx_spv_fd, vf);
            VkShaderModule fs = load_shader_module(ctx, gfx_spv_fd, ff);
            VkPipeline pipe = VK_NULL_HANDLE;
            if (!vs || !fs || !fb || !build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs, fs, env->rp_rgba8, 0, 1, false, &st, 0xFFFFFFFFu, false, &pipe)) {
                ok = false;
            } else {
                VkCommandBuffer cmd = begin_cmd(ctx);
                VkClearValue clr = {.color = {.float32 = {0, 0, 0, 0}}};
                VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_rgba8, fb, {{0, 0}, {GFX_DIM, GFX_DIM}}, 1, &clr};
                vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                vkCmdDraw(cmd, 4, 1, 0, 0);
                vkCmdEndRenderPass(cmd);
                ok = submit_wait_cmd(ctx, cmd) && readback_img(ctx, col0.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
            }
            if (ok) {
                uint8_t pA[4], pB[4];
                px_rgba8(staging.mapped, 14, 14, pA);
                px_rgba8(staging.mapped, 50, 50, pB);
                if (k == 0 || k == 2) {
                    if (pA[0] == pB[0] && pA[1] == pB[1]) ok = false; /* gradient expected */
                } else if (k == 1) {
                    /* flat: both triangles use provoking vertex; each triangle is flat */
                    uint8_t pC[4], pD[4];
                    px_rgba8(staging.mapped, 14, 16, pC);
                    px_rgba8(staging.mapped, 20, 22, pD);
                    if (memcmp(pC, pD, 4) != 0) ok = false;
                } else {
                    if (pA[0] == 0 && pA[1] == 0 && pA[2] == 0) ok = false; /* non-zero dFdx/dFdy */
                }
                csum ^= fnv1a_u32(staging.mapped, GFX_DIM * GFX_DIM * 4u);
            }
            if (pipe) vkDestroyPipeline(ctx->device, pipe, NULL);
            if (vs) vkDestroyShaderModule(ctx->device, vs, NULL);
            if (fs) vkDestroyShaderModule(ctx->device, fs, NULL);
        }
        if (fb) vkDestroyFramebuffer(ctx->device, fb, NULL);
        record_res(results, rcnt, cap, "hw_gfx_ppp_varyings_deriv", ok, false, csum,
                   "ITR linear/flat/noperspective + FOP dFdx/dFdy");
    }

    /* 4. hw_gfx_isp_depth_stencil_zls: 2-pass ZLS depth store/load + discard ATST + depthBias + stencil */
    {
        bool ok = true;
        uint32_t csum = 0;
        VkImageView ds_views[2] = {col0.view, ds_img.view};
        VkFramebuffer fb0 = make_fb(ctx, env->rp_depth_stencil, ds_views, 2);
        VkFramebuffer fb1 = make_fb(ctx, env->rp_depth_stencil_load, ds_views, 2);

        VkShaderModule vs09 = load_shader_module(ctx, gfx_spv_fd, "g09_fs_fragdepth.vert.spv");
        VkShaderModule fs09 = load_shader_module(ctx, gfx_spv_fd, "g09_fs_fragdepth.frag.spv");
        VkShaderModule vs00 = load_shader_module(ctx, gfx_spv_fd, "g00_min_vs_fs.vert.spv");
        VkShaderModule fs00 = load_shader_module(ctx, gfx_spv_fd, "g00_min_vs_fs.frag.spv");
        VkShaderModule vs08 = load_shader_module(ctx, gfx_spv_fd, "g08_fs_discard_atst.vert.spv");
        VkShaderModule fs08 = load_shader_module(ctx, gfx_spv_fd, "g08_fs_discard_atst.frag.spv");

        GfxStateTwinDef st_less = GFX_STATE_TWINS[5]; /* depth LESS + write */
        GfxStateTwinDef st_strip_ds = st_less; st_strip_ds.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        GfxStateTwinDef st_sten = GFX_STATE_TWINS[8]; /* stencil */

        VkPipeline p09 = VK_NULL_HANDLE, p00 = VK_NULL_HANDLE, p08 = VK_NULL_HANDLE, p_sten = VK_NULL_HANDLE;
        ok = fb0 && fb1 && vs09 && fs09 && vs00 && fs00 && vs08 && fs08 &&
             build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs09, fs09, env->rp_depth_stencil, 0, 1, false, &st_strip_ds, 0xFFFFFFFFu, false, &p09) &&
             build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs00, fs00, env->rp_depth_stencil_load, 0, 1, false, &st_less, 0xFFFFFFFFu, false, &p00) &&
             build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs08, fs08, env->rp_depth_stencil, 0, 1, false, &st_strip_ds, 0xFFFFFFFFu, false, &p08) &&
             build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs00, fs00, env->rp_depth_stencil, 0, 1, false, &st_sten, 0xFFFFFFFFu, false, &p_sten);

        /* Pass A + B: ZLS depth store (g09 writes quad with v_color.r ~ 0.9 -> depth 0.9, wait: at left-top v_color.r=0.9, at bottom-right v_color.r=0.2; at x=50,y=14 depth=0.2 < 0.5 -> Pass 2 g00 z=0.5 FAILS LESS; at x=14,y=50 depth=0.85 > 0.5 -> Pass 2 g00 z=0.5 WINS LESS!) */
        if (ok) {
            VkCommandBuffer cmd = begin_cmd(ctx);
            VkClearValue clrs[2];
            clrs[0].color.float32[0] = 0; clrs[0].color.float32[1] = 0; clrs[0].color.float32[2] = 0; clrs[0].color.float32[3] = 0;
            clrs[1].depthStencil.depth = 1.0f; clrs[1].depthStencil.stencil = 0;
            VkRenderPassBeginInfo rbi0 = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_depth_stencil, fb0, {{0, 0}, {GFX_DIM, GFX_DIM}}, 2, clrs};
            vkCmdBeginRenderPass(cmd, &rbi0, VK_SUBPASS_CONTENTS_INLINE);
            set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p09);
            vkCmdDraw(cmd, 4, 1, 0, 0);
            vkCmdEndRenderPass(cmd);

            VkRenderPassBeginInfo rbi1 = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_depth_stencil_load, fb1, {{0, 0}, {GFX_DIM, GFX_DIM}}, 0, NULL};
            vkCmdBeginRenderPass(cmd, &rbi1, VK_SUBPASS_CONTENTS_INLINE);
            set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p00);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRenderPass(cmd);
            ok = submit_wait_cmd(ctx, cmd) && readback_img(ctx, col0.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
            if (ok) {
                /* Wait: center-top (32, 16) vs (28, 36): in g00 tri: (-0.9,-0.9), (0.9,-0.9), (0,0.9). Pixel (32, 24) is inside both! In g01/g09 quad at (32, 16) y~-0.5 -> v_color.r is mixed between ~0.9 (tl=(-0.85,-0.85)) and ~0.15 (tr=(0.85,-0.85))! Actually check bottom-left (18, 12) where g09 has v_color.r~0.75 (>0.5, so g00 z=0.5 wins and overwrites to g00 blue 191) vs right-top (46, 12) where g09 has v_color.r~0.25 (<0.5, so g09 stays green-ish B<100)! */
                uint8_t p_lo_z[4], p_hi_z[4];
                px_rgba8(staging.mapped, 44, 14, p_lo_z);
                px_rgba8(staging.mapped, 20, 14, p_hi_z);
                if (!(p_lo_z[2] < 100 && p_hi_z[2] > 160)) ok = false;
                csum ^= fnv1a_u32(staging.mapped, GFX_DIM * GFX_DIM * 4u);
            }
        }

        /* Discard ATST (g08 discards where v_color.r < 0.25, e.g. right edge (54, 10) vs kept (12, 10)) + Stencil RP smoke */
        if (ok) {
            VkCommandBuffer cmd = begin_cmd(ctx);
            VkClearValue clrs[2];
            memset(clrs, 0, sizeof(clrs));
            clrs[1].depthStencil.depth = 1.0f;
            VkRenderPassBeginInfo rbi0 = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_depth_stencil, fb0, {{0, 0}, {GFX_DIM, GFX_DIM}}, 2, clrs};
            vkCmdBeginRenderPass(cmd, &rbi0, VK_SUBPASS_CONTENTS_INLINE);
            set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p08);
            vkCmdDraw(cmd, 4, 1, 0, 0);
            vkCmdEndRenderPass(cmd);
            VkRenderPassBeginInfo rbi1 = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_depth_stencil_load, fb1, {{0, 0}, {GFX_DIM, GFX_DIM}}, 0, NULL};
            vkCmdBeginRenderPass(cmd, &rbi1, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdEndRenderPass(cmd);
            ok = submit_wait_cmd(ctx, cmd) && readback_img(ctx, col0.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
            if (ok) {
                uint8_t p_kept[4], p_disc[4];
                px_rgba8(staging.mapped, 12, 12, p_kept);
                px_rgba8(staging.mapped, 54, 12, p_disc);
                if (!(p_kept[3] == 255 && p_disc[3] == 0)) ok = false;
                csum ^= fnv1a_u32(staging.mapped, GFX_DIM * GFX_DIM * 4u);
            }
        }

        if (ok) {
            VkCommandBuffer cmd = begin_cmd(ctx);
            VkClearValue clrs[2];
            memset(clrs, 0, sizeof(clrs));
            clrs[1].depthStencil.depth = 1.0f;
            VkRenderPassBeginInfo rbi0 = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_depth_stencil, fb0, {{0, 0}, {GFX_DIM, GFX_DIM}}, 2, clrs};
            vkCmdBeginRenderPass(cmd, &rbi0, VK_SUBPASS_CONTENTS_INLINE);
            set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_sten);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRenderPass(cmd);
            VkRenderPassBeginInfo rbi1 = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_depth_stencil_load, fb1, {{0, 0}, {GFX_DIM, GFX_DIM}}, 0, NULL};
            vkCmdBeginRenderPass(cmd, &rbi1, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdEndRenderPass(cmd);
            ok = submit_wait_cmd(ctx, cmd);
        }

        record_res(results, rcnt, cap, "hw_gfx_isp_depth_stencil_zls", ok, false, csum,
                   "ZLS D32S8 store/load + gl_FragDepth + discard ATST + stencil");
        if (fb0) vkDestroyFramebuffer(ctx->device, fb0, NULL);
        if (fb1) vkDestroyFramebuffer(ctx->device, fb1, NULL);
        if (p09) vkDestroyPipeline(ctx->device, p09, NULL);
        if (p00) vkDestroyPipeline(ctx->device, p00, NULL);
        if (p08) vkDestroyPipeline(ctx->device, p08, NULL);
        if (p_sten) vkDestroyPipeline(ctx->device, p_sten, NULL);
        if (vs09) vkDestroyShaderModule(ctx->device, vs09, NULL);
        if (fs09) vkDestroyShaderModule(ctx->device, fs09, NULL);
        if (vs00) vkDestroyShaderModule(ctx->device, vs00, NULL);
        if (fs00) vkDestroyShaderModule(ctx->device, fs00, NULL);
        if (vs08) vkDestroyShaderModule(ctx->device, vs08, NULL);
        if (fs08) vkDestroyShaderModule(ctx->device, fs08, NULL);
    }

    /* 5. hw_gfx_dce_scissor_viewport */
    {
        VkShaderModule vs00 = load_shader_module(ctx, gfx_spv_fd, "g00_min_vs_fs.vert.spv");
        VkShaderModule fs00 = load_shader_module(ctx, gfx_spv_fd, "g00_min_vs_fs.frag.spv");
        VkPipeline p = VK_NULL_HANDLE;
        VkFramebuffer fb = make_fb(ctx, env->rp_rgba8, &col0.view, 1);
        bool ok = vs00 && fs00 && fb &&
                  build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs00, fs00, env->rp_rgba8, 0, 1, false, NULL, 0xFFFFFFFFu, false, &p);
        if (ok) {
            VkCommandBuffer cmd = begin_cmd(ctx);
            VkClearValue clr = {.color = {.float32 = {0, 0, 0, 0}}};
            VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_rgba8, fb, {{0, 0}, {GFX_DIM, GFX_DIM}}, 1, &clr};
            vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            set_dyn_vp_sc(cmd, 20, 20, 24, 24);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRenderPass(cmd);
            ok = submit_wait_cmd(ctx, cmd) && readback_img(ctx, col0.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
            if (ok) {
                uint8_t pin[4], pout[4];
                px_rgba8(staging.mapped, 32, 32, pin);
                px_rgba8(staging.mapped, 16, 16, pout);
                if (!(pin[3] == 255 && pin[2] > 180 && pout[3] == 0)) ok = false;
            }
        }
        record_res(results, rcnt, cap, "hw_gfx_dce_scissor_viewport", ok, false,
                   fnv1a_u32(staging.mapped, GFX_DIM * GFX_DIM * 4u),
                   "Scissor rect [20..44] clips outside pixels");
        if (fb) vkDestroyFramebuffer(ctx->device, fb, NULL);
        if (p) vkDestroyPipeline(ctx->device, p, NULL);
        if (vs00) vkDestroyShaderModule(ctx->device, vs00, NULL);
        if (fs00) vkDestroyShaderModule(ctx->device, fs00, NULL);
    }

    /* 6. hw_gfx_pbe_formats_mrt_blend_subpass: g12 MRT + blend + g11 subpassLoad + RGBA16F */
    {
        bool ok = true;
        uint32_t csum = 0;
        /* Subtest A: MRT 2RT */
        {
            VkImageView views[2] = {col0.view, col1.view};
            VkFramebuffer fb = make_fb(ctx, env->rp_mrt2, views, 2);
            VkShaderModule vs = load_shader_module(ctx, gfx_spv_fd, "g12_fs_mrt_2rt.vert.spv");
            VkShaderModule fs = load_shader_module(ctx, gfx_spv_fd, "g12_fs_mrt_2rt.frag.spv");
            GfxStateTwinDef st = GFX_STATE_TWINS[3];
            VkPipeline p = VK_NULL_HANDLE;
            if (!fb || !vs || !fs || !build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs, fs, env->rp_mrt2, 0, 2, false, &st, 0xFFFFFFFFu, false, &p)) {
                ok = false;
            } else {
                VkCommandBuffer cmd = begin_cmd(ctx);
                VkClearValue clrs[2]; memset(clrs, 0, sizeof(clrs));
                VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_mrt2, fb, {{0, 0}, {GFX_DIM, GFX_DIM}}, 2, clrs};
                vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
                vkCmdDraw(cmd, 4, 1, 0, 0);
                vkCmdEndRenderPass(cmd);
                ok = submit_wait_cmd(ctx, cmd) && readback_img(ctx, col0.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
                uint8_t rt0[4] = {0}, rt1[4] = {0};
                if (ok) px_rgba8(staging.mapped, 32, 32, rt0);
                if (ok) ok = readback_img(ctx, col1.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
                if (ok) {
                    px_rgba8(staging.mapped, 32, 32, rt1);
                    if (abs((int)rt0[0] + (int)rt1[0] - 255) > 6) ok = false;
                    csum ^= fnv1a_u32(rt0, 4) ^ fnv1a_u32(rt1, 4);
                }
            }
            if (fb) vkDestroyFramebuffer(ctx->device, fb, NULL);
            if (p) vkDestroyPipeline(ctx->device, p, NULL);
            if (vs) vkDestroyShaderModule(ctx->device, vs, NULL);
            if (fs) vkDestroyShaderModule(ctx->device, fs, NULL);
        }

        /* Subtest B: Alpha blend */
        if (ok) {
            VkFramebuffer fb = make_fb(ctx, env->rp_rgba8, &col0.view, 1);
            VkShaderModule vs = load_shader_module(ctx, gfx_spv_fd, "g13_vs_vtx_attrib.vert.spv");
            VkShaderModule fs = load_shader_module(ctx, gfx_spv_fd, "g13_vs_vtx_attrib.frag.spv");
            GfxStateTwinDef st = GFX_STATE_TWINS[9]; /* blend_enable */
            VkPipeline p = VK_NULL_HANDLE;
            const float bverts[] = {-1,-1, 1,0,0,0.5f,  1,-1, 1,0,0,0.5f,  0,1, 1,0,0,0.5f};
            memcpy(vbo.mapped, bverts, sizeof(bverts));
            if (!fb || !vs || !fs || !build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs, fs, env->rp_rgba8, 0, 1, true, &st, 0xFFFFFFFFu, false, &p)) {
                ok = false;
            } else {
                VkCommandBuffer cmd = begin_cmd(ctx);
                VkClearValue clr = {.color = {.float32 = {0.0f, 0.0f, 1.0f, 1.0f}}};
                VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_rgba8, fb, {{0, 0}, {GFX_DIM, GFX_DIM}}, 1, &clr};
                vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
                VkDeviceSize off = 0;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
                vkCmdBindVertexBuffers(cmd, 0, 1, &vbo.buf, &off);
                vkCmdDraw(cmd, 3, 1, 0, 0);
                vkCmdEndRenderPass(cmd);
                ok = submit_wait_cmd(ctx, cmd) && readback_img(ctx, col0.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
                if (ok) {
                    uint8_t px[4]; px_rgba8(staging.mapped, 32, 16, px);
                    if (!(abs((int)px[0] - 128) <= 8 && px[1] < 8 && abs((int)px[2] - 128) <= 8)) ok = false;
                    csum ^= fnv1a_u32(px, 4);
                }
            }
            if (fb) vkDestroyFramebuffer(ctx->device, fb, NULL);
            if (p) vkDestroyPipeline(ctx->device, p, NULL);
            if (vs) vkDestroyShaderModule(ctx->device, vs, NULL);
            if (fs) vkDestroyShaderModule(ctx->device, fs, NULL);
        }

        /* Subtest C: 2-subpass PSB_RD */
        if (ok) {
            VkDescriptorImageInfo ii = {VK_NULL_HANDLE, col0.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet wds; memset(&wds, 0, sizeof(wds));
            wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wds.dstSet = dset; wds.dstBinding = 1; wds.descriptorCount = 1;
            wds.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT; wds.pImageInfo = &ii;
            vkUpdateDescriptorSets(ctx->device, 1, &wds, 0, NULL);

            VkImageView views[2] = {col0.view, col1.view};
            VkFramebuffer fb = make_fb(ctx, env->rp_subpass, views, 2);
            VkShaderModule vs0 = load_shader_module(ctx, gfx_spv_fd, "g00_min_vs_fs.vert.spv");
            VkShaderModule fs0 = load_shader_module(ctx, gfx_spv_fd, "g00_min_vs_fs.frag.spv");
            VkShaderModule vs1 = load_shader_module(ctx, gfx_spv_fd, "g11_fs_subpass_psb_rd.vert.spv");
            VkShaderModule fs1 = load_shader_module(ctx, gfx_spv_fd, "g11_fs_subpass_psb_rd.frag.spv");
            GfxStateTwinDef st1 = GFX_STATE_TWINS[3];
            VkPipeline p0 = VK_NULL_HANDLE, p1 = VK_NULL_HANDLE;
            if (!fb || !vs0 || !fs0 || !vs1 || !fs1 ||
                !build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs0, fs0, env->rp_subpass, 0, 1, false, NULL, 0xFFFFFFFFu, false, &p0) ||
                !build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs1, fs1, env->rp_subpass, 1, 1, false, &st1, 0xFFFFFFFFu, false, &p1)) {
                ok = false;
            } else {
                VkCommandBuffer cmd = begin_cmd(ctx);
                VkClearValue clrs[2]; memset(clrs, 0, sizeof(clrs));
                VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_subpass, fb, {{0, 0}, {GFX_DIM, GFX_DIM}}, 2, clrs};
                vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p0);
                vkCmdDraw(cmd, 3, 1, 0, 0);
                vkCmdNextSubpass(cmd, VK_SUBPASS_CONTENTS_INLINE);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p1);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, env->pl, 0, 1, &dset, 0, NULL);
                vkCmdDraw(cmd, 4, 1, 0, 0);
                vkCmdEndRenderPass(cmd);
                ok = submit_wait_cmd(ctx, cmd) && readback_img(ctx, col1.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
                if (ok) {
                    uint8_t px[4]; px_rgba8(staging.mapped, 32, 24, px);
                    /* subpassLoad gives ~(64,128,191,255) + v_color*0.25 -> B > 191, R > 64 */
                    if (!(px[2] >= 195 && px[0] >= 75)) ok = false;
                    csum ^= fnv1a_u32(px, 4);
                }
            }
            if (fb) vkDestroyFramebuffer(ctx->device, fb, NULL);
            if (p0) vkDestroyPipeline(ctx->device, p0, NULL);
            if (p1) vkDestroyPipeline(ctx->device, p1, NULL);
            if (vs0) vkDestroyShaderModule(ctx->device, vs0, NULL);
            if (fs0) vkDestroyShaderModule(ctx->device, fs0, NULL);
            if (vs1) vkDestroyShaderModule(ctx->device, vs1, NULL);
            if (fs1) vkDestroyShaderModule(ctx->device, fs1, NULL);
        }
        record_res(results, rcnt, cap, "hw_gfx_pbe_formats_mrt_blend_subpass", ok, false, csum,
                   "MRT 2-RT + alpha blend + 2-subpass PSB_RD");
    }

    /* 7. hw_gfx_msaa_4x_resolve */
    {
        VkImageView views[2] = {msaa_img.view, col0.view};
        VkFramebuffer fb = make_fb(ctx, env->rp_msaa4, views, 2);
        VkShaderModule vs = load_shader_module(ctx, gfx_spv_fd, "g00_min_vs_fs.vert.spv");
        VkShaderModule fs = load_shader_module(ctx, gfx_spv_fd, "g00_min_vs_fs.frag.spv");
        GfxStateTwinDef st = GFX_STATE_TWINS[10];
        VkPipeline p_half = VK_NULL_HANDLE;
        bool ok = fb && vs && fs &&
                  build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs, fs, env->rp_msaa4, 0, 1, false, &st, 0x5u, false, &p_half);
        if (ok) {
            VkCommandBuffer cmd = begin_cmd(ctx);
            VkClearValue clrs[2]; memset(clrs, 0, sizeof(clrs));
            VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_msaa4, fb, {{0, 0}, {GFX_DIM, GFX_DIM}}, 2, clrs};
            vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            set_dyn_vp_sc(cmd, 0, 0, GFX_DIM, GFX_DIM);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_half);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            vkCmdEndRenderPass(cmd);
            ok = submit_wait_cmd(ctx, cmd) && readback_img(ctx, col0.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
            if (ok) {
                uint8_t px[4]; px_rgba8(staging.mapped, 32, 24, px);
                /* 2/4 samples of (0.25,0.50,0.75,1.0) -> ~(32,64,96,128) */
                if (!(abs((int)px[3] - 128) <= 10 && abs((int)px[2] - 96) <= 10)) ok = false;
            }
        }
        record_res(results, rcnt, cap, "hw_gfx_msaa_4x_resolve", ok, false,
                   fnv1a_u32(staging.mapped, GFX_DIM * GFX_DIM * 4u),
                   "4x MSAA sampleMask=0x5 + resolve attachment");
        if (fb) vkDestroyFramebuffer(ctx->device, fb, NULL);
        if (p_half) vkDestroyPipeline(ctx->device, p_half, NULL);
        if (vs) vkDestroyShaderModule(ctx->device, vs, NULL);
        if (fs) vkDestroyShaderModule(ctx->device, fs, NULL);
    }

    /* 8. hw_gfx_texstate_sample2d */
    {
        /* Upload 4 mip levels: mip0=red(32x32), mip1=blue(16x16), mip2=green(8x8), mip3=white(4x4) */
        uint8_t *tp = (uint8_t *)tex_stage.mapped;
        size_t offs[4] = {0, 32*32*4, 32*32*4 + 16*16*4, 32*32*4 + 16*16*4 + 8*8*4};
        uint32_t dims[4] = {32, 16, 8, 4};
        const uint8_t mcols[4][4] = {{255,0,0,255}, {0,0,255,255}, {0,255,0,255}, {255,255,255,255}};
        for (int m = 0; m < 4; ++m) {
            uint32_t npx = dims[m] * dims[m];
            for (uint32_t k = 0; k < npx; ++k) memcpy(tp + offs[m] + k * 4u, mcols[m], 4);
        }
        VkCommandBuffer cmd = begin_cmd(ctx);
        cmd_img_barrier(cmd, tex_img.img, VK_IMAGE_ASPECT_COLOR_BIT, 0, 4,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        0, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copies[4];
        memset(copies, 0, sizeof(copies));
        for (int m = 0; m < 4; ++m) {
            copies[m].bufferOffset = offs[m];
            copies[m].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            copies[m].imageSubresource.mipLevel = (uint32_t)m;
            copies[m].imageSubresource.layerCount = 1;
            copies[m].imageExtent.width = dims[m];
            copies[m].imageExtent.height = dims[m];
            copies[m].imageExtent.depth = 1;
        }
        vkCmdCopyBufferToImage(cmd, tex_stage.buf, tex_img.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 4, copies);
        cmd_img_barrier(cmd, tex_img.img, VK_IMAGE_ASPECT_COLOR_BIT, 0, 4,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        bool ok = submit_wait_cmd(ctx, cmd);

        VkDescriptorImageInfo sii = {smp_linear, tex_img.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet wds; memset(&wds, 0, sizeof(wds));
        wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds.dstSet = dset; wds.dstBinding = 0; wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; wds.pImageInfo = &sii;
        vkUpdateDescriptorSets(ctx->device, 1, &wds, 0, NULL);

        const char *smp_names[3] = {"g05_fs_tex_sample2d", "g06_fs_tex_sample2d_lod", "g07_fs_tex_sample2d_bias"};
        VkFramebuffer fb = make_fb(ctx, env->rp_rgba8, &col0.view, 1);
        GfxStateTwinDef st = GFX_STATE_TWINS[3];
        uint32_t csum = 0;
        for (int s = 0; s < 3 && ok; ++s) {
            char vf[96], ff[96];
            snprintf(vf, sizeof(vf), "%s.vert.spv", smp_names[s]);
            snprintf(ff, sizeof(ff), "%s.frag.spv", smp_names[s]);
            VkShaderModule vs = load_shader_module(ctx, gfx_spv_fd, vf);
            VkShaderModule fs = load_shader_module(ctx, gfx_spv_fd, ff);
            VkPipeline p = VK_NULL_HANDLE;
            if (!fb || !vs || !fs || !build_gfx_pipeline(ctx, env, VK_NULL_HANDLE, vs, fs, env->rp_rgba8, 0, 1, false, &st, 0xFFFFFFFFu, false, &p)) {
                ok = false;
            } else {
                VkCommandBuffer rcmd = begin_cmd(ctx);
                VkClearValue clr = {.color = {.float32 = {0, 0, 0, 0}}};
                VkRenderPassBeginInfo rbi = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, NULL, env->rp_rgba8, fb, {{0, 0}, {GFX_DIM, GFX_DIM}}, 1, &clr};
                vkCmdBeginRenderPass(rcmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                set_dyn_vp_sc(rcmd, 0, 0, GFX_DIM, GFX_DIM);
                vkCmdBindPipeline(rcmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
                vkCmdBindDescriptorSets(rcmd, VK_PIPELINE_BIND_POINT_GRAPHICS, env->pl, 0, 1, &dset, 0, NULL);
                vkCmdDraw(rcmd, 4, 1, 0, 0);
                vkCmdEndRenderPass(rcmd);
                ok = submit_wait_cmd(ctx, rcmd) && readback_img(ctx, col0.img, VK_FORMAT_R8G8B8A8_UNORM, GFX_DIM, GFX_DIM, &staging);
                if (ok) {
                    uint8_t px[4]; px_rgba8(staging.mapped, 32, 32, px);
                    /* g05 normal=mip0 red(255,0,0), g06 lod=1.0 -> mip1 blue(0,0,255), g07 bias=0.5 -> mip0 or mip1 */
                    if (s == 0 && !(px[0] > 240 && px[2] < 10)) ok = false;
                    if (s == 1 && !(px[2] > 240 && px[0] < 10)) ok = false;
                    if (s == 2 && !(px[3] == 255)) ok = false;
                    csum ^= fnv1a_u32(px, 4);
                }
            }
            if (p) vkDestroyPipeline(ctx->device, p, NULL);
            if (vs) vkDestroyShaderModule(ctx->device, vs, NULL);
            if (fs) vkDestroyShaderModule(ctx->device, fs, NULL);
        }
        if (fb) vkDestroyFramebuffer(ctx->device, fb, NULL);
        record_res(results, rcnt, cap, "hw_gfx_texstate_sample2d", ok, false, csum,
                   "4-mip TEXSTATE + ISA_SMP normal/lod/bias");
    }

    if (smp_linear) vkDestroySampler(ctx->device, smp_linear, NULL);
    if (dpool) vkDestroyDescriptorPool(ctx->device, dpool, NULL);

cleanup:
    destroy_gpu_buf(ctx, &staging);
    destroy_gpu_buf(ctx, &vbo);
    destroy_gpu_buf(ctx, &ibo);
    destroy_gpu_buf(ctx, &ind_buf);
    destroy_gpu_buf(ctx, &tex_stage);
    destroy_gpu_img(ctx, &col0);
    destroy_gpu_img(ctx, &col1);
    destroy_gpu_img(ctx, &ds_img);
    destroy_gpu_img(ctx, &msaa_img);
    destroy_gpu_img(ctx, &tex_img);
}

static bool write_hw_report(const VkCtx *ctx, int out_fd, const HwTestResult *res, size_t cnt) {
    int fd = openat(out_fd, "hw_execution_report.json",
                    O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    FILE *fp = fdopen(fd, "wb");
    if (!fp) { close(fd); return false; }

    int pass = 0, fail = 0, skip = 0;
    for (size_t i = 0; i < cnt; ++i) {
        if (strcmp(res[i].status, "PASS") == 0) ++pass;
        else if (strcmp(res[i].status, "SKIP") == 0) ++skip;
        else ++fail;
    }

    fprintf(fp, "{\n  \"schema_version\": 1,\n  \"device\": {\n    \"device_name\": ");
    freepvr_json_escape_fputs(fp, ctx->props.deviceName);
    fprintf(fp, ",\n    \"vendor_id\": \"0x%04x\",\n    \"device_id\": \"0x%04x\",\n",
            ctx->props.vendorID, ctx->props.deviceID);
    fprintf(fp, "    \"api_version\": \"%u.%u.%u\",\n    \"driver_version\": \"0x%08x\",\n",
            VK_API_VERSION_MAJOR(ctx->props.apiVersion),
            VK_API_VERSION_MINOR(ctx->props.apiVersion),
            VK_API_VERSION_PATCH(ctx->props.apiVersion),
            ctx->props.driverVersion);
    fprintf(fp, "    \"driver_name\": ");
    freepvr_json_escape_fputs(fp, ctx->driver_props.driverName);
    fprintf(fp, ",\n    \"driver_info\": ");
    freepvr_json_escape_fputs(fp, ctx->driver_props.driverInfo);
    fprintf(fp, ",\n    \"subgroup_size\": %u\n  },\n", ctx->subgroup_props.subgroupSize);
    fprintf(fp, "  \"summary\": {\"total\": %zu, \"pass\": %d, \"fail\": %d, \"skip\": %d},\n",
            cnt, pass, fail, skip);
    fprintf(fp, "  \"tests\": [\n");
    for (size_t i = 0; i < cnt; ++i) {
        fprintf(fp, "    {\"name\": ");
        freepvr_json_escape_fputs(fp, res[i].name);
        fprintf(fp, ", \"status\": ");
        freepvr_json_escape_fputs(fp, res[i].status);
        fprintf(fp, ", \"checksum\": \"0x%08x\", \"detail\": ", res[i].checksum);
        freepvr_json_escape_fputs(fp, res[i].detail);
        fprintf(fp, "}%s\n", (i + 1 < cnt) ? "," : "");
    }
    fprintf(fp, "  ]\n}\n");
    return fclose(fp) == 0 && fail == 0;
}

int main(int argc, char **argv) {
    const char *comp_dir = NULL;
    const char *gfx_dir = NULL;
    const char *out_dir = NULL;
    bool capture_gfx = false, af32_sqrt = false;
    bool run_hw = false;
    uint32_t dev_idx = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--compute-spv-dir") == 0 && i + 1 < argc) comp_dir = argv[++i];
        else if (strcmp(argv[i], "--graphics-spv-dir") == 0 && i + 1 < argc) gfx_dir = argv[++i];
        else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--capture-graphics") == 0) capture_gfx = true;
        else if (strcmp(argv[i], "--af32-sqrt") == 0) af32_sqrt = true;
        else if (strcmp(argv[i], "--run-hw") == 0) run_hw = true;
        else if (strcmp(argv[i], "--device-index") == 0 && i + 1 < argc) dev_idx = (uint32_t)strtoul(argv[++i], NULL, 10);
        else {
            fprintf(stderr, "Usage: %s --out-dir <dir> [--compute-spv-dir <dir>] [--graphics-spv-dir <dir>] [--capture-graphics] [--af32-sqrt] [--run-hw] [--device-index N]\n", argv[0]);
            return 2;
        }
    }
    if (!out_dir || (!capture_gfx && !run_hw && !af32_sqrt) || (af32_sqrt && !gfx_dir)) {
        fprintf(stderr, "[err] Require --out-dir and a mode; --af32-sqrt requires --graphics-spv-dir\n");
        return 2;
    }

    int comp_fd = -1, gfx_fd = -1, out_fd = -1;
    out_fd = open(out_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (out_fd < 0) {
        fprintf(stderr, "[err] Cannot open out-dir %s\n", out_dir);
        return 1;
    }
    if (comp_dir) {
        comp_fd = open(comp_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (comp_fd < 0) { freepvr_close_fd(out_fd); return 1; }
    }
    if (gfx_dir) {
        gfx_fd = open(gfx_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (gfx_fd < 0) { freepvr_close_fd(comp_fd); freepvr_close_fd(out_fd); return 1; }
    }

    VkCtx ctx;
    if (!init_vk_ctx(&ctx, dev_idx)) {
        freepvr_close_fd(comp_fd); freepvr_close_fd(gfx_fd); freepvr_close_fd(out_fd);
        return 1;
    }
    GfxEnv genv;
    if (!init_gfx_env(&ctx, &genv)) {
        destroy_gfx_env(&ctx, &genv);
        destroy_vk_ctx(&ctx);
        freepvr_close_fd(comp_fd); freepvr_close_fd(gfx_fd); freepvr_close_fd(out_fd);
        return 1;
    }

    bool all_ok = !af32_sqrt || run_af32_sqrt(&ctx, &genv, gfx_fd, out_fd);
    if (capture_gfx) {
        if (gfx_fd < 0 || !run_capture_graphics(&ctx, &genv, gfx_fd, out_fd)) {
            all_ok = false;
        }
    }
    if (run_hw) {
        HwTestResult results[32];
        size_t rcnt = 0;
        if (comp_fd >= 0) {
            ComputeEnv cenv;
            if (init_compute_env(&ctx, &cenv)) {
                run_compute_hw_suite(&ctx, &cenv, comp_fd, results, &rcnt, 32);
            } else {
                record_res(results, &rcnt, 32, "hw_compute_setup", false, false, 0u, "ComputeEnv init failed");
            }
            destroy_compute_env(&ctx, &cenv);
        }
        if (gfx_fd >= 0) {
            run_graphics_hw_suite(&ctx, &genv, gfx_fd, results, &rcnt, 32);
        }
        if (!write_hw_report(&ctx, out_fd, results, rcnt)) {
            all_ok = false;
        }
    }

    destroy_gfx_env(&ctx, &genv);
    destroy_vk_ctx(&ctx);
    freepvr_close_fd(comp_fd);
    freepvr_close_fd(gfx_fd);
    freepvr_close_fd(out_fd);
    return all_ok ? 0 : 1;
}

#endif
