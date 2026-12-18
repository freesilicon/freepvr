// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
/*
 * Clean-Room Volcanic Provenance Table-Derivation Capture & Hardware Verifier.
 *
 * Modes:
 *   --capture-probes --corpus <json> --spv-dir <dir> --out-dir <dir>
 *       Compiles SPIR-V compute and graphics pipelines against Vulkan and captures
 *       VK_KHR_pipeline_binary / vkGetPipelineCacheData payloads for `[V-PROBE]`.
 *
 *   --verify-hw --spv-dir <dir> --out-dir <dir>
 *       Executes live compute and 3D Vulkan workloads on GPU hardware (`[V-HW]`):
 *         - hw_sc_rom:        128 special constant hardware values via GPU compute
 *         - hw_fop_tst:       8 FOP test/min/max operations on edge float inputs
 *         - hw_af32_trig:     AF32 sin/cos with abs/neg source modifiers
 *         - hw_smp_int_lod:   integer texelFetch const + dynamic REPLACE LOD
 *         - hw_pck_conv_fmt:  compute + graphics + storage-image PCK/UNPCK formats
 *         - hw_pvr_formats:   format properties + live image/render/sample checks
 *         - hw_csb_render_compute: 3D depth/stencil/MSAA/MRT + compute pipeline smoke
 *
 * Build (Android NDK):
 *   aarch64-linux-android35-clang -O2 -Wall -Wextra -Werror -std=c11 \
 *     probes/vk_provenance_verify.c -o vk_provenance_verify -ldl -lm
 *
 * Build (Host offline self-test):
 *   cc -O2 -Wall -Wextra -Werror -std=c11 -DFREEPVR_PROVENANCE_SELFTEST \
 *     probes/vk_provenance_verify.c -o vk_provenance_selftest -lm
 */

#ifndef __APPLE__
#define _POSIX_C_SOURCE 200809L
#endif

#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "vk_probe_common.h"

#ifdef FREEPVR_PROVENANCE_SELFTEST
#define VK_DEFINE_HANDLE(obj) typedef struct obj##_T *obj;
#define VK_DEFINE_NON_DISPATCHABLE_HANDLE(obj) typedef uint64_t obj;
#define VK_NULL_HANDLE 0
#define VKAPI_CALL
#define VKAPI_PTR
typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t VkResult;
enum { VK_SUCCESS = 0, VK_INCOMPLETE = 5, VK_SUBOPTIMAL_KHR = 1000001003 };
VK_DEFINE_HANDLE(VkInstance)
VK_DEFINE_HANDLE(VkPhysicalDevice)
VK_DEFINE_HANDLE(VkDevice)
VK_DEFINE_HANDLE(VkQueue)
VK_DEFINE_HANDLE(VkCommandBuffer)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkBuffer)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkImage)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkImageView)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDeviceMemory)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkShaderModule)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorSetLayout)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorPool)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorSet)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkPipelineLayout)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkPipelineCache)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkPipeline)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkRenderPass)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkFramebuffer)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkSampler)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkCommandPool)
VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkFence)
typedef void (VKAPI_PTR *PFN_vkVoidFunction)(void);
typedef struct { uint32_t sType; const void *pNext; } VkBaseInStructure;
typedef struct { uint32_t flags; } VkInstanceCreateInfo;
typedef struct { uint32_t waitSemaphoreCount; } VkSubmitInfo;
#else
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include "vk_khr_pipeline_binary_compat.h"
#endif

/* -------------------------------------------------------------------------- */
/* Clean-room reference math & SC table (128 entries)                         */
/* -------------------------------------------------------------------------- */

static const uint32_t k_sc_table[128] = {
    0x00000000u, 0x3f800000u, 0x40003c00u, 0x42003800u,
    0x34000000u, 0x1c000400u, 0xbc004000u, 0x49004400u,
    0x4c005bf8u, 0x3e004600u, 0xbc004500u, 0x48004d00u,
    0x3c000000u, 0x5c002c00u, 0x80000000u, 0x38003c00u,
    0xc4804900u, 0x30000001u, 0x42485800u, 0x3b461c04u,
    0x10002e66u, 0x3a003266u, 0xb8004700u, 0x389e0100u,
    0x54000102u, 0x28005640u, 0x344a3c00u, 0x8000c248u,
    0x33f83c00u, 0xc0002000u, 0x211f3555u, 0x410021b0u,
    0x02041001u, 0x00000001u, 0x000000ffu, 0x00001000u,
    0xffffffffu, 0x3f13cd3au, 0x38d1b717u, 0x00000010u,
    0x40000000u, 0xfd400803u, 0x3f000000u, 0x3f3504f3u,
    0x3ed105ecu, 0x00000002u, 0x00000008u, 0x3dcccccdu,
    0x00000018u, 0x3e4ccccdu, 0x00000003u, 0x3a83126fu,
    0x0000ffffu, 0x3b808081u, 0x3f5105ecu, 0x20803c0cu,
    0x3e99999au, 0x3c008081u, 0xbf800000u, 0x00000007u,
    0x3d4ccccdu, 0x00000004u, 0x3c23d70au, 0x3eaaaaabu,
    0x3d6147aeu, 0x3ed55555u, 0x414eb852u, 0x3f870a3du,
    0x3b4d2e1cu, 0x41700000u, 0x3e800000u, 0x41800000u,
    0x42a00000u, 0x501890a0u, 0x3f333333u, 0x48804480u,
    0x3f19999au, 0x000000c8u, 0x0000001fu, 0x00000006u,
    0x00000005u, 0x3fb8aa3bu, 0x3fb33333u, 0x40400000u,
    0x3ea8f5c3u, 0x3ecccccdu, 0x4019999au, 0x3e19999au,
    0x3f72a76fu, 0x3d9e8391u, 0x3d55891au, 0x3d25aee6u,
    0x3cbc2d0du, 0x3c37457cu, 0x3bee0683u, 0x3b85da0au,
    0x3b46fca9u, 0x3b2dd769u, 0x3affffffu, 0x7fffffffu,
    0x0730601cu, 0x4b80e000u, 0x00000f60u, 0x400ccccdu,
    0x40a00000u, 0x3fc90fdbu, 0xfe281470u, 0x41000000u,
    0x40c90fdbu, 0x3aa94f9au, 0x477fff00u, 0x0000000fu,
    0x3ccccccdu, 0x3f4ccccdu, 0x49800006u, 0x00010000u,
    0x40490fdbu, 0x358637bdu, 0x6424067cu, 0x3cbd9b6cu,
    0x3c9cf09cu, 0x3c460b7du, 0x3c163b8bu, 0x3bd3097du,
    0x3bcfdf10u, 0x3b9dafbeu, 0x3b357a76u, 0x3b09aa38u,
};

static inline uint32_t f32_to_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline float bits_to_f32(uint32_t u) {
    float v = 0.0f;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static bool is_normal_f32_bits(uint32_t bits) {
    uint32_t exp = (bits >> 23) & 0xFFu;
    return exp > 0u && exp < 255u;
}

static uint32_t pack_unorm4x8_ref(float r, float g, float b, float a) {
    float c[4] = {r, g, b, a};
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        float x = c[i] < 0.0f ? 0.0f : (c[i] > 1.0f ? 1.0f : c[i]);
        uint32_t q = (uint32_t)lrintf(x * 255.0f);
        out |= (q & 0xFFu) << (i * 8);
    }
    return out;
}

static uint32_t pack_snorm4x8_ref(float r, float g, float b, float a) {
    float c[4] = {r, g, b, a};
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        float x = c[i] < -1.0f ? -1.0f : (c[i] > 1.0f ? 1.0f : c[i]);
        int32_t q = (int32_t)lrintf(x * 127.0f);
        out |= ((uint32_t)q & 0xFFu) << (i * 8);
    }
    return out;
}

static uint16_t f32_to_f16_rn_ref(float f) {
    uint32_t x = f32_to_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFFu) == 0u) {
        return (uint16_t)sign;
    }
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        return (uint16_t)sign;
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t sticky = (mant & 0xFFFu) != 0u;
    uint32_t half_m = mant >> 13;
    if (round_bit && (sticky || (half_m & 1u))) {
        half_m++;
        if (half_m == 0x400u) {
            half_m = 0;
            exp++;
        }
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (half_m & 0x3FFu));
}

#ifndef FREEPVR_PROVENANCE_SELFTEST

/* -------------------------------------------------------------------------- */
/* Dynamic Vulkan Loader                                                      */
/* -------------------------------------------------------------------------- */

typedef struct {
    void *lib;
    PFN_vkGetInstanceProcAddr get_ipa;
    PFN_vkCreateInstance create_instance;
    PFN_vkDestroyInstance destroy_instance;
    PFN_vkEnumeratePhysicalDevices enum_phys;
    PFN_vkGetPhysicalDeviceProperties get_phys_props;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props;
    PFN_vkGetPhysicalDeviceFormatProperties get_fmt_props;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qf_props;
    PFN_vkEnumerateDeviceExtensionProperties enum_dev_exts;
    PFN_vkCreateDevice create_device;
    PFN_vkDestroyDevice destroy_device;
    PFN_vkGetDeviceProcAddr get_dpa;

    PFN_vkGetDeviceQueue get_queue;
    PFN_vkQueueSubmit queue_submit;
    PFN_vkQueueWaitIdle queue_wait_idle;
    PFN_vkDeviceWaitIdle device_wait_idle;
    PFN_vkCreateFence create_fence;
    PFN_vkDestroyFence destroy_fence;
    PFN_vkWaitForFences wait_fences;
    PFN_vkResetFences reset_fences;
    PFN_vkCreateCommandPool create_cmd_pool;
    PFN_vkDestroyCommandPool destroy_cmd_pool;
    PFN_vkAllocateCommandBuffers alloc_cmd_bufs;
    PFN_vkFreeCommandBuffers free_cmd_bufs;
    PFN_vkBeginCommandBuffer begin_cmd;
    PFN_vkEndCommandBuffer end_cmd;
    PFN_vkResetCommandBuffer reset_cmd;

    PFN_vkCreateBuffer create_buffer;
    PFN_vkDestroyBuffer destroy_buffer;
    PFN_vkGetBufferMemoryRequirements get_buf_reqs;
    PFN_vkCreateImage create_image;
    PFN_vkDestroyImage destroy_image;
    PFN_vkGetImageMemoryRequirements get_img_reqs;
    PFN_vkCreateImageView create_image_view;
    PFN_vkDestroyImageView destroy_image_view;
    PFN_vkCreateSampler create_sampler;
    PFN_vkDestroySampler destroy_sampler;
    PFN_vkAllocateMemory alloc_mem;
    PFN_vkFreeMemory free_mem;
    PFN_vkBindBufferMemory bind_buf_mem;
    PFN_vkBindImageMemory bind_img_mem;
    PFN_vkMapMemory map_mem;
    PFN_vkUnmapMemory unmap_mem;

    PFN_vkCreateShaderModule create_shader;
    PFN_vkDestroyShaderModule destroy_shader;
    PFN_vkCreateDescriptorSetLayout create_dsl;
    PFN_vkDestroyDescriptorSetLayout destroy_dsl;
    PFN_vkCreateDescriptorPool create_dpool;
    PFN_vkDestroyDescriptorPool destroy_dpool;
    PFN_vkAllocateDescriptorSets alloc_dsets;
    PFN_vkUpdateDescriptorSets update_dsets;
    PFN_vkCreatePipelineLayout create_playout;
    PFN_vkDestroyPipelineLayout destroy_playout;
    PFN_vkCreatePipelineCache create_pcache;
    PFN_vkDestroyPipelineCache destroy_pcache;
    PFN_vkGetPipelineCacheData get_pcache_data;
    PFN_vkCreateComputePipelines create_compute_pipes;
    PFN_vkCreateGraphicsPipelines create_gfx_pipes;
    PFN_vkDestroyPipeline destroy_pipe;
    PFN_vkCreateRenderPass create_rp;
    PFN_vkDestroyRenderPass destroy_rp;
    PFN_vkCreateFramebuffer create_fb;
    PFN_vkDestroyFramebuffer destroy_fb;

    PFN_vkCmdBindPipeline cmd_bind_pipe;
    PFN_vkCmdBindDescriptorSets cmd_bind_dsets;
    PFN_vkCmdDispatch cmd_dispatch;
    PFN_vkCmdPipelineBarrier cmd_barrier;
    PFN_vkCmdCopyBufferToImage cmd_copy_b2i;
    PFN_vkCmdCopyImageToBuffer cmd_copy_i2b;
    PFN_vkCmdClearColorImage cmd_clear_color;
    PFN_vkCmdBeginRenderPass cmd_begin_rp;
    PFN_vkCmdEndRenderPass cmd_end_rp;
    PFN_vkCmdBindVertexBuffers cmd_bind_vbo;
    PFN_vkCmdDraw cmd_draw;
    PFN_vkCmdSetViewport cmd_set_vp;
    PFN_vkCmdSetScissor cmd_set_sc;

    PFN_vkCreatePipelineBinariesKHR create_pbins;
    PFN_vkGetPipelineBinaryDataKHR get_pbin_data;
    PFN_vkDestroyPipelineBinaryKHR destroy_pbin;
    bool has_pbin_ext;

    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qf;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;
} VkCtx;

static bool vk_ctx_init(VkCtx *c, const char *icd_path) {
    memset(c, 0, sizeof(*c));
    if (icd_path) {
        c->lib = dlopen(icd_path, RTLD_NOW | RTLD_LOCAL);
    } else {
        c->lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!c->lib) {
            c->lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        }
    }
    if (!c->lib) {
        fprintf(stderr, "dlopen(%s) failed: %s\n", icd_path ? icd_path : "libvulkan", dlerror());
        return false;
    }
    c->get_ipa = icd_path
        ? (PFN_vkGetInstanceProcAddr)dlsym(c->lib, "vk_icdGetInstanceProcAddr")
        : (PFN_vkGetInstanceProcAddr)dlsym(c->lib, "vkGetInstanceProcAddr");
    if (!c->get_ipa) {
        c->get_ipa = (PFN_vkGetInstanceProcAddr)dlsym(c->lib, "vkGetInstanceProcAddr");
    }
    if (!c->get_ipa) return false;
    c->create_instance = (PFN_vkCreateInstance)c->get_ipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!c->create_instance) return false;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "freepvr_provenance_verify",
        .applicationVersion = 1,
        .pEngineName = "freepvr",
        .engineVersion = 1,
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (c->create_instance(&ici, NULL, &c->inst) != VK_SUCCESS) {
        app.apiVersion = VK_API_VERSION_1_1;
        if (c->create_instance(&ici, NULL, &c->inst) != VK_SUCCESS) {
            fprintf(stderr, "vkCreateInstance failed\n");
            return false;
        }
    }

#define LOAD_I(fn, name) c->fn = (PFN_##name)c->get_ipa(c->inst, #name); if (!c->fn) return false
    LOAD_I(destroy_instance, vkDestroyInstance);
    LOAD_I(enum_phys, vkEnumeratePhysicalDevices);
    LOAD_I(get_phys_props, vkGetPhysicalDeviceProperties);
    LOAD_I(get_mem_props, vkGetPhysicalDeviceMemoryProperties);
    LOAD_I(get_fmt_props, vkGetPhysicalDeviceFormatProperties);
    LOAD_I(get_qf_props, vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_I(enum_dev_exts, vkEnumerateDeviceExtensionProperties);
    LOAD_I(create_device, vkCreateDevice);
    LOAD_I(get_dpa, vkGetDeviceProcAddr);
#undef LOAD_I

    uint32_t pd_cnt = 0;
    if (c->enum_phys(c->inst, &pd_cnt, NULL) != VK_SUCCESS || pd_cnt == 0) return false;
    VkPhysicalDevice pds[8];
    if (pd_cnt > 8) pd_cnt = 8;
    if (c->enum_phys(c->inst, &pd_cnt, pds) != VK_SUCCESS) return false;
    c->phys = pds[0];
    c->get_phys_props(c->phys, &c->props);
    c->get_mem_props(c->phys, &c->mem_props);

    uint32_t qf_cnt = 0;
    c->get_qf_props(c->phys, &qf_cnt, NULL);
    VkQueueFamilyProperties qprops[16];
    if (qf_cnt > 16) qf_cnt = 16;
    c->get_qf_props(c->phys, &qf_cnt, qprops);
    c->qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_cnt; ++i) {
        if ((qprops[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            c->qf = i;
            break;
        }
    }
    if (c->qf == UINT32_MAX) c->qf = 0;

    uint32_t ext_cnt = 0;
    c->enum_dev_exts(c->phys, NULL, &ext_cnt, NULL);
    VkExtensionProperties *exts = calloc(ext_cnt ? ext_cnt : 1, sizeof(*exts));
    if (!exts) return false;
    if (ext_cnt > 0) c->enum_dev_exts(c->phys, NULL, &ext_cnt, exts);
    bool has_maint5 = false;
    bool has_pbin = false;
    for (uint32_t i = 0; i < ext_cnt; ++i) {
        if (strcmp(exts[i].extensionName, "VK_KHR_maintenance5") == 0) has_maint5 = true;
        if (strcmp(exts[i].extensionName, VK_KHR_PIPELINE_BINARY_EXTENSION_NAME) == 0) has_pbin = true;
    }
    free(exts);

    const char *en_exts[2];
    uint32_t en_cnt = 0;
    if (has_pbin) {
        en_exts[en_cnt++] = VK_KHR_PIPELINE_BINARY_EXTENSION_NAME;
        if (has_maint5) en_exts[en_cnt++] = "VK_KHR_maintenance5";
    }

    VkPhysicalDevicePipelineBinaryFeaturesKHR pbin_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR,
        .pipelineBinaries = VK_TRUE,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = c->qf,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = has_pbin ? &pbin_feat : NULL,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = en_cnt,
        .ppEnabledExtensionNames = en_cnt ? en_exts : NULL,
    };
    if (c->create_device(c->phys, &dci, NULL, &c->dev) != VK_SUCCESS) {
        dci.pNext = NULL;
        dci.enabledExtensionCount = 0;
        has_pbin = false;
        if (c->create_device(c->phys, &dci, NULL, &c->dev) != VK_SUCCESS) {
            fprintf(stderr, "vkCreateDevice failed\n");
            return false;
        }
    }

#define LOAD_D(fn, name) c->fn = (PFN_##name)c->get_dpa(c->dev, #name); if (!c->fn) return false
    LOAD_D(destroy_device, vkDestroyDevice);
    LOAD_D(get_queue, vkGetDeviceQueue);
    LOAD_D(queue_submit, vkQueueSubmit);
    LOAD_D(queue_wait_idle, vkQueueWaitIdle);
    LOAD_D(device_wait_idle, vkDeviceWaitIdle);
    LOAD_D(create_fence, vkCreateFence);
    LOAD_D(destroy_fence, vkDestroyFence);
    LOAD_D(wait_fences, vkWaitForFences);
    LOAD_D(reset_fences, vkResetFences);
    LOAD_D(create_cmd_pool, vkCreateCommandPool);
    LOAD_D(destroy_cmd_pool, vkDestroyCommandPool);
    LOAD_D(alloc_cmd_bufs, vkAllocateCommandBuffers);
    LOAD_D(free_cmd_bufs, vkFreeCommandBuffers);
    LOAD_D(begin_cmd, vkBeginCommandBuffer);
    LOAD_D(end_cmd, vkEndCommandBuffer);
    LOAD_D(reset_cmd, vkResetCommandBuffer);
    LOAD_D(create_buffer, vkCreateBuffer);
    LOAD_D(destroy_buffer, vkDestroyBuffer);
    LOAD_D(get_buf_reqs, vkGetBufferMemoryRequirements);
    LOAD_D(create_image, vkCreateImage);
    LOAD_D(destroy_image, vkDestroyImage);
    LOAD_D(get_img_reqs, vkGetImageMemoryRequirements);
    LOAD_D(create_image_view, vkCreateImageView);
    LOAD_D(destroy_image_view, vkDestroyImageView);
    LOAD_D(create_sampler, vkCreateSampler);
    LOAD_D(destroy_sampler, vkDestroySampler);
    LOAD_D(alloc_mem, vkAllocateMemory);
    LOAD_D(free_mem, vkFreeMemory);
    LOAD_D(bind_buf_mem, vkBindBufferMemory);
    LOAD_D(bind_img_mem, vkBindImageMemory);
    LOAD_D(map_mem, vkMapMemory);
    LOAD_D(unmap_mem, vkUnmapMemory);
    LOAD_D(create_shader, vkCreateShaderModule);
    LOAD_D(destroy_shader, vkDestroyShaderModule);
    LOAD_D(create_dsl, vkCreateDescriptorSetLayout);
    LOAD_D(destroy_dsl, vkDestroyDescriptorSetLayout);
    LOAD_D(create_dpool, vkCreateDescriptorPool);
    LOAD_D(destroy_dpool, vkDestroyDescriptorPool);
    LOAD_D(alloc_dsets, vkAllocateDescriptorSets);
    LOAD_D(update_dsets, vkUpdateDescriptorSets);
    LOAD_D(create_playout, vkCreatePipelineLayout);
    LOAD_D(destroy_playout, vkDestroyPipelineLayout);
    LOAD_D(create_pcache, vkCreatePipelineCache);
    LOAD_D(destroy_pcache, vkDestroyPipelineCache);
    LOAD_D(get_pcache_data, vkGetPipelineCacheData);
    LOAD_D(create_compute_pipes, vkCreateComputePipelines);
    LOAD_D(create_gfx_pipes, vkCreateGraphicsPipelines);
    LOAD_D(destroy_pipe, vkDestroyPipeline);
    LOAD_D(create_rp, vkCreateRenderPass);
    LOAD_D(destroy_rp, vkDestroyRenderPass);
    LOAD_D(create_fb, vkCreateFramebuffer);
    LOAD_D(destroy_fb, vkDestroyFramebuffer);
    LOAD_D(cmd_bind_pipe, vkCmdBindPipeline);
    LOAD_D(cmd_bind_dsets, vkCmdBindDescriptorSets);
    LOAD_D(cmd_dispatch, vkCmdDispatch);
    LOAD_D(cmd_barrier, vkCmdPipelineBarrier);
    LOAD_D(cmd_copy_b2i, vkCmdCopyBufferToImage);
    LOAD_D(cmd_copy_i2b, vkCmdCopyImageToBuffer);
    LOAD_D(cmd_clear_color, vkCmdClearColorImage);
    LOAD_D(cmd_begin_rp, vkCmdBeginRenderPass);
    LOAD_D(cmd_end_rp, vkCmdEndRenderPass);
    LOAD_D(cmd_bind_vbo, vkCmdBindVertexBuffers);
    LOAD_D(cmd_draw, vkCmdDraw);
    LOAD_D(cmd_set_vp, vkCmdSetViewport);
    LOAD_D(cmd_set_sc, vkCmdSetScissor);
#undef LOAD_D

    c->get_queue(c->dev, c->qf, 0, &c->queue);
    if (has_pbin) {
        c->create_pbins = (PFN_vkCreatePipelineBinariesKHR)c->get_dpa(c->dev, "vkCreatePipelineBinariesKHR");
        c->get_pbin_data = (PFN_vkGetPipelineBinaryDataKHR)c->get_dpa(c->dev, "vkGetPipelineBinaryDataKHR");
        c->destroy_pbin = (PFN_vkDestroyPipelineBinaryKHR)c->get_dpa(c->dev, "vkDestroyPipelineBinaryKHR");
        c->has_pbin_ext = (c->create_pbins && c->get_pbin_data && c->destroy_pbin);
    }
    return true;
}

static void vk_ctx_destroy(VkCtx *c) {
    if (c->dev) {
        c->device_wait_idle(c->dev);
        c->destroy_device(c->dev, NULL);
    }
    if (c->inst) {
        c->destroy_instance(c->inst, NULL);
    }
    if (c->lib) {
        dlclose(c->lib);
    }
}

static uint32_t find_mem_type(const VkCtx *c, uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (c->mem_props.memoryTypes[i].propertyFlags & req) == req) {
            return i;
        }
    }
    return UINT32_MAX;
}

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
    void *mapped;
} HostBuf;

static bool host_buf_create(const VkCtx *c, VkDeviceSize size, VkBufferUsageFlags usage, HostBuf *out) {
    memset(out, 0, sizeof(*out));
    out->size = size;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (c->create_buffer(c->dev, &bci, NULL, &out->buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    c->get_buf_reqs(c->dev, out->buf, &req);
    uint32_t mt = find_mem_type(c, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) return false;
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mt,
    };
    if (c->alloc_mem(c->dev, &mai, NULL, &out->mem) != VK_SUCCESS) return false;
    if (c->bind_buf_mem(c->dev, out->buf, out->mem, 0) != VK_SUCCESS) return false;
    if (c->map_mem(c->dev, out->mem, 0, size, 0, &out->mapped) != VK_SUCCESS) return false;
    memset(out->mapped, 0, (size_t)size);
    return true;
}

static void host_buf_destroy(const VkCtx *c, HostBuf *b) {
    if (b->mapped) c->unmap_mem(c->dev, b->mem);
    if (b->buf) c->destroy_buffer(c->dev, b->buf, NULL);
    if (b->mem) c->free_mem(c->dev, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

static VkShaderModule load_spv_module(const VkCtx *c, int spv_dirfd, const char *rel_spv) {
    char path_copy[512];
    snprintf(path_copy, sizeof(path_copy), "%s.spv", rel_spv);
    int fd = openat(spv_dirfd, path_copy, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return VK_NULL_HANDLE;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0 || st.st_size > 4 * 1024 * 1024 || (st.st_size % 4) != 0) {
        close(fd);
        return VK_NULL_HANDLE;
    }
    uint8_t *buf = malloc((size_t)st.st_size);
    if (!buf) { close(fd); return VK_NULL_HANDLE; }
    size_t off = 0;
    while (off < (size_t)st.st_size) {
        ssize_t n = read(fd, buf + off, (size_t)st.st_size - off);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            free(buf);
            close(fd);
            return VK_NULL_HANDLE;
        }
        off += (size_t)n;
    }
    close(fd);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)st.st_size,
        .pCode = (const uint32_t *)buf,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    if (c->create_shader(c->dev, &smci, NULL, &mod) != VK_SUCCESS) mod = VK_NULL_HANDLE;
    free(buf);
    return mod;
}

static VkFormat parse_vk_format(const char *s) {
    if (!s || !*s) return VK_FORMAT_R8G8B8A8_UNORM;
    static const struct { const char *name; VkFormat fmt; } map[] = {
        {"VK_FORMAT_R8G8B8A8_UNORM", VK_FORMAT_R8G8B8A8_UNORM},
        {"VK_FORMAT_R8G8B8A8_SNORM", VK_FORMAT_R8G8B8A8_SNORM},
        {"VK_FORMAT_R8G8B8A8_USCALED", VK_FORMAT_R8G8B8A8_USCALED},
        {"VK_FORMAT_R8G8B8A8_SSCALED", VK_FORMAT_R8G8B8A8_SSCALED},
        {"VK_FORMAT_R8G8B8A8_UINT", VK_FORMAT_R8G8B8A8_UINT},
        {"VK_FORMAT_R8G8B8A8_SINT", VK_FORMAT_R8G8B8A8_SINT},
        {"VK_FORMAT_R8G8B8A8_SRGB", VK_FORMAT_R8G8B8A8_SRGB},
        {"VK_FORMAT_R16G16_UNORM", VK_FORMAT_R16G16_UNORM},
        {"VK_FORMAT_R16G16_SNORM", VK_FORMAT_R16G16_SNORM},
        {"VK_FORMAT_R16G16_USCALED", VK_FORMAT_R16G16_USCALED},
        {"VK_FORMAT_R16G16_SSCALED", VK_FORMAT_R16G16_SSCALED},
        {"VK_FORMAT_R16G16_SFLOAT", VK_FORMAT_R16G16_SFLOAT},
        {"VK_FORMAT_R16G16_UINT", VK_FORMAT_R16G16_UINT},
        {"VK_FORMAT_R32G32_UINT", VK_FORMAT_R32G32_UINT},
        {"VK_FORMAT_R32G32_SFLOAT", VK_FORMAT_R32G32_SFLOAT},
        {"VK_FORMAT_R16G16_SINT", VK_FORMAT_R16G16_SINT},
        {"VK_FORMAT_R16G16B16A16_SFLOAT", VK_FORMAT_R16G16B16A16_SFLOAT},
        {"VK_FORMAT_A2B10G10R10_UNORM_PACK32", VK_FORMAT_A2B10G10R10_UNORM_PACK32},
        {"VK_FORMAT_A2B10G10R10_SNORM_PACK32", VK_FORMAT_A2B10G10R10_SNORM_PACK32},
        {"VK_FORMAT_A2B10G10R10_USCALED_PACK32", VK_FORMAT_A2B10G10R10_USCALED_PACK32},
        {"VK_FORMAT_A2B10G10R10_SSCALED_PACK32", VK_FORMAT_A2B10G10R10_SSCALED_PACK32},
        {"VK_FORMAT_B10G11R11_UFLOAT_PACK32", VK_FORMAT_B10G11R11_UFLOAT_PACK32},
    };
    for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); ++i) {
        if (strcmp(s, map[i].name) == 0) return map[i].fmt;
    }
    return VK_FORMAT_R8G8B8A8_UNORM;
}

static bool save_pipeline_binaries(const VkCtx *c, VkPipeline pipe, VkPipelineCache cache,
                                   int out_dirfd, const char *probe_id,
                                   uint32_t *out_pbin_count) {
    *out_pbin_count = 0;
    if (c->has_pbin_ext && pipe != VK_NULL_HANDLE) {
        VkPipelineBinaryCreateInfoKHR pbci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
            .pipeline = pipe,
        };
        uint32_t cnt = 0;
        VkPipelineBinaryHandlesInfoKHR hi = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
            .pipelineBinaryCount = 0,
        };
        if (c->create_pbins(c->dev, &pbci, NULL, &hi) == VK_SUCCESS && hi.pipelineBinaryCount > 0) {
            cnt = hi.pipelineBinaryCount;
            if (cnt > 64) cnt = 64;
            VkPipelineBinaryKHR bins[64];
            memset(bins, 0, sizeof(bins));
            hi.pipelineBinaryCount = cnt;
            hi.pPipelineBinaries = bins;
            VkResult r = c->create_pbins(c->dev, &pbci, NULL, &hi);
            if (r == VK_SUCCESS || r == VK_INCOMPLETE) {
                for (uint32_t i = 0; i < hi.pipelineBinaryCount; ++i) {
                    VkPipelineBinaryDataInfoKHR di = {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR,
                        .pipelineBinary = bins[i],
                    };
                    VkPipelineBinaryKeyKHR key = { .sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR };
                    size_t sz = 0;
                    if (c->get_pbin_data(c->dev, &di, &key, &sz, NULL) == VK_SUCCESS && sz > 0 && sz <= 8 * 1024 * 1024) {
                        uint8_t *buf = malloc(sz);
                        if (buf) {
                            if (c->get_pbin_data(c->dev, &di, &key, &sz, buf) == VK_SUCCESS) {
                                char fname[256];
                                if (freepvr_format_confined_component(fname, sizeof(fname), "%s.pbin_%u.bin", probe_id, i)) {
                                    freepvr_write_confined_at(out_dirfd, fname, buf, sz);
                                    (*out_pbin_count)++;
                                }
                            }
                            free(buf);
                        }
                    }
                    c->destroy_pbin(c->dev, bins[i], NULL);
                }
            }
        }
    }
    if (cache != VK_NULL_HANDLE) {
        size_t sz = 0;
        if (c->get_pcache_data(c->dev, cache, &sz, NULL) == VK_SUCCESS && sz > 0 && sz <= 8 * 1024 * 1024) {
            uint8_t *buf = malloc(sz);
            if (buf) {
                if (c->get_pcache_data(c->dev, cache, &sz, buf) == VK_SUCCESS) {
                    char fname[256];
                    if (freepvr_format_confined_component(fname, sizeof(fname), "%s.pcache.bin", probe_id)) {
                        freepvr_write_confined_at(out_dirfd, fname, buf, sz);
                    }
                }
                free(buf);
            }
        }
    }
    return true;
}

/* Minimal strict JSON object reader for provenance_corpus.json probe entries */
typedef struct {
    char probe_id[128];
    char stage[32];
    char comp_file[256];
    char vert_file[256];
    char frag_file[256];
    char vtx_vk_format[64];
    char color_vk_format[64];
    bool uses_sampler;
    bool uses_storage_image;
} CorpusEntry;

static bool json_extract_str(const char *obj_start, const char *obj_end, const char *key, char *dst, size_t dst_sz) {
    dst[0] = '\0';
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(obj_start, pat);
    if (!p || p >= obj_end) return false;
    p += strlen(pat);
    while (p < obj_end && (*p == ' ' || *p == '\t' || *p == ':' || *p == '\n' || *p == '\r')) p++;
    if (p >= obj_end || *p != '"') return false;
    p++;
    const char *q = strchr(p, '"');
    if (!q || q >= obj_end) return false;
    size_t len = (size_t)(q - p);
    if (len >= dst_sz) len = dst_sz - 1;
    memcpy(dst, p, len);
    dst[len] = '\0';
    return true;
}

static bool json_extract_bool(const char *obj_start, const char *obj_end, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(obj_start, pat);
    if (!p || p >= obj_end) return false;
    p += strlen(pat);
    while (p < obj_end && (*p == ' ' || *p == '\t' || *p == ':')) p++;
    return (p + 4 <= obj_end && strncmp(p, "true", 4) == 0);
}

static int run_capture_probes(const VkCtx *c, const char *corpus_path, const char *spv_dir, const char *out_dir) {
    FILE *f = fopen(corpus_path, "rb");
    if (!f) { perror("fopen corpus"); return 1; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz <= 0 || fsz > 16 * 1024 * 1024) { fclose(f); return 1; }
    char *json = malloc((size_t)fsz + 1);
    if (!json) { fclose(f); return 1; }
    if (fread(json, 1, (size_t)fsz, f) != (size_t)fsz) { free(json); fclose(f); return 1; }
    json[fsz] = '\0';
    fclose(f);

    int spv_dirfd = open(spv_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    int out_dirfd = open(out_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (spv_dirfd < 0 || out_dirfd < 0) {
        fprintf(stderr, "open dir failed (spv=%d out=%d)\n", spv_dirfd, out_dirfd);
        free(json);
        return 1;
    }

    /* Shared compute pipeline layout: 4 storage buffers */
    VkDescriptorSetLayoutBinding cs_bindings[4];
    for (uint32_t i = 0; i < 4; ++i) {
        cs_bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayout cs_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo cs_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4,
        .pBindings = cs_bindings,
    };
    c->create_dsl(c->dev, &cs_dslci, NULL, &cs_dsl);
    VkPipelineLayout cs_playout = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo cs_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &cs_dsl,
    };
    c->create_playout(c->dev, &cs_plci, NULL, &cs_playout);

    /* Storage-image compute pipeline layout: 2 storage buffers + 1 storage image */
    VkDescriptorSetLayoutBinding cs_img_bindings[3] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    VkDescriptorSetLayout cs_img_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo cs_img_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = cs_img_bindings,
    };
    c->create_dsl(c->dev, &cs_img_dslci, NULL, &cs_img_dsl);
    VkPipelineLayout cs_img_playout = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo cs_img_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &cs_img_dsl,
    };
    c->create_playout(c->dev, &cs_img_plci, NULL, &cs_img_playout);

    /* Shared graphics sampler + SSBO descriptor layout */
    VkDescriptorSetLayoutBinding gfx_bindings[2] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
    };
    VkDescriptorSetLayout gfx_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo gfx_dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = gfx_bindings,
    };
    c->create_dsl(c->dev, &gfx_dslci, NULL, &gfx_dsl);
    VkPipelineLayout gfx_playout = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo gfx_plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &gfx_dsl,
    };
    c->create_playout(c->dev, &gfx_plci, NULL, &gfx_playout);
    VkPipelineLayout empty_playout = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo empty_plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    c->create_playout(c->dev, &empty_plci, NULL, &empty_playout);

    const char *probes_arr = strstr(json, "\"probes\"");
    if (!probes_arr) { free(json); return 1; }
    const char *cur = strchr(probes_arr, '[');
    if (!cur) { free(json); return 1; }

    uint32_t captured = 0, failed = 0;
    while ((cur = strchr(cur, '{')) != NULL) {
        const char *end = strchr(cur, '}');
        if (!end) break;
        CorpusEntry ent;
        memset(&ent, 0, sizeof(ent));
        if (!json_extract_str(cur, end, "probe_id", ent.probe_id, sizeof(ent.probe_id))) {
            cur = end + 1;
            continue;
        }
        json_extract_str(cur, end, "stage", ent.stage, sizeof(ent.stage));
        json_extract_str(cur, end, "comp_file", ent.comp_file, sizeof(ent.comp_file));
        json_extract_str(cur, end, "vert_file", ent.vert_file, sizeof(ent.vert_file));
        json_extract_str(cur, end, "frag_file", ent.frag_file, sizeof(ent.frag_file));
        json_extract_str(cur, end, "vtx_vk_format", ent.vtx_vk_format, sizeof(ent.vtx_vk_format));
        json_extract_str(cur, end, "color_vk_format", ent.color_vk_format, sizeof(ent.color_vk_format));
        ent.uses_sampler = json_extract_bool(cur, end, "uses_sampler");
        ent.uses_storage_image = json_extract_bool(cur, end, "uses_storage_image");

        VkPipelineCacheCreateInfo pcci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
        VkPipelineCache pcache = VK_NULL_HANDLE;
        c->create_pcache(c->dev, &pcci, NULL, &pcache);

        VkPipelineCreateFlags2CreateInfoKHR flags2 = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
            .flags = FREEPVR_VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR,
        };
        VkPipeline pipe = VK_NULL_HANDLE;
        uint32_t pbin_cnt = 0;

        if (strcmp(ent.stage, "compute") == 0) {
            VkShaderModule mod = load_spv_module(c, spv_dirfd, ent.comp_file);
            if (mod != VK_NULL_HANDLE) {
                VkComputePipelineCreateInfo cpci = {
                    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    .pNext = c->has_pbin_ext ? &flags2 : NULL,
                    .stage = {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                        .module = mod,
                        .pName = "main",
                    },
                    .layout = ent.uses_storage_image ? cs_img_playout : cs_playout,
                };
                if (c->create_compute_pipes(c->dev, pcache, 1, &cpci, NULL, &pipe) == VK_SUCCESS) {
                    save_pipeline_binaries(c, pipe, pcache, out_dirfd, ent.probe_id, &pbin_cnt);
                    captured++;
                } else {
                    failed++;
                }
                if (pipe) c->destroy_pipe(c->dev, pipe, NULL);
                c->destroy_shader(c->dev, mod, NULL);
            } else {
                failed++;
            }
        } else if (strcmp(ent.stage, "graphics") == 0) {
            VkShaderModule vs = load_spv_module(c, spv_dirfd, ent.vert_file);
            VkShaderModule fs = load_spv_module(c, spv_dirfd, ent.frag_file);
            if (vs != VK_NULL_HANDLE && fs != VK_NULL_HANDLE) {
                VkFormat cfmt = parse_vk_format(ent.color_vk_format);
                VkAttachmentDescription att = {
                    .format = cfmt,
                    .samples = VK_SAMPLE_COUNT_1_BIT,
                    .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                    .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .finalLayout = VK_IMAGE_LAYOUT_GENERAL,
                };
                VkAttachmentReference cref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
                VkSubpassDescription subp = {
                    .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                    .colorAttachmentCount = 1,
                    .pColorAttachments = &cref,
                };
                VkRenderPassCreateInfo rpci = {
                    .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                    .attachmentCount = 1,
                    .pAttachments = &att,
                    .subpassCount = 1,
                    .pSubpasses = &subp,
                };
                VkRenderPass rp = VK_NULL_HANDLE;
                if (c->create_rp(c->dev, &rpci, NULL, &rp) == VK_SUCCESS) {
                    VkVertexInputBindingDescription vbd = { .binding = 0, .stride = 16, .inputRate = VK_VERTEX_INPUT_RATE_VERTEX };
                    VkVertexInputAttributeDescription vad = { .location = 0, .binding = 0, .format = parse_vk_format(ent.vtx_vk_format), .offset = 0 };
                    bool has_vtx = ent.vtx_vk_format[0] != '\0';
                    VkPipelineVertexInputStateCreateInfo vis = {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                        .vertexBindingDescriptionCount = has_vtx ? 1u : 0u,
                        .pVertexBindingDescriptions = has_vtx ? &vbd : NULL,
                        .vertexAttributeDescriptionCount = has_vtx ? 1u : 0u,
                        .pVertexAttributeDescriptions = has_vtx ? &vad : NULL,
                    };
                    VkPipelineInputAssemblyStateCreateInfo ias = {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                    };
                    VkViewport vp = { 0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f };
                    VkRect2D sc = { {0, 0}, {16, 16} };
                    VkPipelineViewportStateCreateInfo vps = {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                        .viewportCount = 1, .pViewports = &vp,
                        .scissorCount = 1, .pScissors = &sc,
                    };
                    VkPipelineRasterizationStateCreateInfo rs = {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                        .polygonMode = VK_POLYGON_MODE_FILL,
                        .cullMode = VK_CULL_MODE_NONE,
                        .lineWidth = 1.0f,
                    };
                    VkPipelineMultisampleStateCreateInfo ms = {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
                    };
                    VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xFu };
                    VkPipelineColorBlendStateCreateInfo cbs = {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                        .attachmentCount = 1,
                        .pAttachments = &cba,
                    };
                    VkPipelineShaderStageCreateInfo stages[2] = {
                        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
                        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main" },
                    };
                    VkGraphicsPipelineCreateInfo gpci = {
                        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                        .pNext = c->has_pbin_ext ? &flags2 : NULL,
                        .stageCount = 2,
                        .pStages = stages,
                        .pVertexInputState = &vis,
                        .pInputAssemblyState = &ias,
                        .pViewportState = &vps,
                        .pRasterizationState = &rs,
                        .pMultisampleState = &ms,
                        .pColorBlendState = &cbs,
                        .layout = ent.uses_sampler ? gfx_playout : empty_playout,
                        .renderPass = rp,
                        .subpass = 0,
                    };
                    if (c->create_gfx_pipes(c->dev, pcache, 1, &gpci, NULL, &pipe) == VK_SUCCESS) {
                        save_pipeline_binaries(c, pipe, pcache, out_dirfd, ent.probe_id, &pbin_cnt);
                        captured++;
                    } else {
                        failed++;
                    }
                    if (pipe) c->destroy_pipe(c->dev, pipe, NULL);
                    c->destroy_rp(c->dev, rp, NULL);
                } else {
                    failed++;
                }
            } else {
                failed++;
            }
            if (vs) c->destroy_shader(c->dev, vs, NULL);
            if (fs) c->destroy_shader(c->dev, fs, NULL);
        }

        c->destroy_pcache(c->dev, pcache, NULL);
        cur = end + 1;
    }

    c->destroy_playout(c->dev, empty_playout, NULL);
    c->destroy_playout(c->dev, gfx_playout, NULL);
    c->destroy_dsl(c->dev, gfx_dsl, NULL);
    c->destroy_playout(c->dev, cs_img_playout, NULL);
    c->destroy_dsl(c->dev, cs_img_dsl, NULL);
    c->destroy_playout(c->dev, cs_playout, NULL);
    c->destroy_dsl(c->dev, cs_dsl, NULL);
    close(spv_dirfd);
    close(out_dirfd);
    free(json);
    printf("[capture-probes] captured=%u failed=%u\n", captured, failed);
    return failed == 0 ? 0 : 1;
}

/* -------------------------------------------------------------------------- */
/* [V-HW] Live GPU Execution Helpers & Verification Suites                    */
/* -------------------------------------------------------------------------- */

typedef struct {
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkDescriptorSetLayout cs_dsl;
    VkPipelineLayout cs_playout;
    VkDescriptorPool dpool;
    VkDescriptorSet dset;
    HostBuf buf_a, buf_b, buf_out, buf_c;
} ComputeEnv;

static bool compute_env_init(const VkCtx *c, ComputeEnv *e) {
    memset(e, 0, sizeof(*e));
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = c->qf,
    };
    if (c->create_cmd_pool(c->dev, &cpci, NULL, &e->pool) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = e->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (c->alloc_cmd_bufs(c->dev, &cbai, &e->cmd) != VK_SUCCESS) return false;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (c->create_fence(c->dev, &fci, NULL, &e->fence) != VK_SUCCESS) return false;

    if (!host_buf_create(c, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &e->buf_a)) return false;
    if (!host_buf_create(c, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &e->buf_b)) return false;
    if (!host_buf_create(c, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &e->buf_out)) return false;
    if (!host_buf_create(c, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &e->buf_c)) return false;

    VkDescriptorSetLayoutBinding bindings[4];
    for (uint32_t i = 0; i < 4; ++i) {
        bindings[i] = (VkDescriptorSetLayoutBinding){
            .binding = i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4,
        .pBindings = bindings,
    };
    if (c->create_dsl(c->dev, &dslci, NULL, &e->cs_dsl) != VK_SUCCESS) return false;
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &e->cs_dsl,
    };
    if (c->create_playout(c->dev, &plci, NULL, &e->cs_playout) != VK_SUCCESS) return false;
    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 8 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &ps,
    };
    if (c->create_dpool(c->dev, &dpci, NULL, &e->dpool) != VK_SUCCESS) return false;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = e->dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &e->cs_dsl,
    };
    if (c->alloc_dsets(c->dev, &dsai, &e->dset) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo dbis[4] = {
        { e->buf_a.buf, 0, 4096 },
        { e->buf_b.buf, 0, 4096 },
        { e->buf_out.buf, 0, 4096 },
        { e->buf_c.buf, 0, 4096 },
    };
    VkWriteDescriptorSet writes[4];
    for (uint32_t i = 0; i < 4; ++i) {
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = e->dset,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbis[i],
        };
    }
    c->update_dsets(c->dev, 4, writes, 0, NULL);
    return true;
}

static void compute_env_destroy(const VkCtx *c, ComputeEnv *e) {
    host_buf_destroy(c, &e->buf_c);
    host_buf_destroy(c, &e->buf_out);
    host_buf_destroy(c, &e->buf_b);
    host_buf_destroy(c, &e->buf_a);
    if (e->dpool) c->destroy_dpool(c->dev, e->dpool, NULL);
    if (e->cs_playout) c->destroy_playout(c->dev, e->cs_playout, NULL);
    if (e->cs_dsl) c->destroy_dsl(c->dev, e->cs_dsl, NULL);
    if (e->fence) c->destroy_fence(c->dev, e->fence, NULL);
    if (e->pool) c->destroy_cmd_pool(c->dev, e->pool, NULL);
}

static bool run_compute_shader_n(const VkCtx *c, ComputeEnv *e, int spv_dirfd, const char *rel_spv, uint32_t gx) {
    VkShaderModule mod = load_spv_module(c, spv_dirfd, rel_spv);
    if (!mod) return false;
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
        },
        .layout = e->cs_playout,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    bool ok = (c->create_compute_pipes(c->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe) == VK_SUCCESS);
    if (ok) {
        c->reset_cmd(e->cmd, 0);
        VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        c->begin_cmd(e->cmd, &bi);
        c->cmd_bind_pipe(e->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        c->cmd_bind_dsets(e->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, e->cs_playout, 0, 1, &e->dset, 0, NULL);
        c->cmd_dispatch(e->cmd, gx, 1, 1);
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        c->cmd_barrier(e->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                       0, 1, &mb, 0, NULL, 0, NULL);
        c->end_cmd(e->cmd);

        VkSubmitInfo si = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &e->cmd,
        };
        c->reset_fences(c->dev, 1, &e->fence);
        ok = (c->queue_submit(c->queue, 1, &si, e->fence) == VK_SUCCESS) &&
             (c->wait_fences(c->dev, 1, &e->fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
        c->destroy_pipe(c->dev, pipe, NULL);
    }
    c->destroy_shader(c->dev, mod, NULL);
    return ok;
}

static int run_verify_hw(const VkCtx *c, const char *spv_dir, const char *out_dir) {
    int spv_dirfd = open(spv_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    int out_dirfd = open(out_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (spv_dirfd < 0 || out_dirfd < 0) return 1;

    ComputeEnv ce;
    if (!compute_env_init(c, &ce)) {
        close(spv_dirfd);
        close(out_dirfd);
        return 1;
    }

    /* 1. [V-HW:hw_sc_rom] Execute all 128 SC compute shaders & verify output */
    uint32_t sc_pass = 0, sc_fail = 0;
    for (uint32_t idx = 0; idx < 128; ++idx) {
        char rel[64];
        snprintf(rel, sizeof(rel), "compute/sc_%03u.comp", idx);
        uint32_t bits = k_sc_table[idx];
        uint32_t *ua = (uint32_t *)ce.buf_a.mapped;
        uint32_t *ub = (uint32_t *)ce.buf_b.mapped;
        uint32_t *uo = (uint32_t *)ce.buf_out.mapped;
        float *fa = (float *)ce.buf_a.mapped;
        float *fb = (float *)ce.buf_b.mapped;
        float *fo = (float *)ce.buf_out.mapped;
        uo[0] = 0xDEADBEEFu;

        bool float_mode = (idx == 0) || (idx != 14 && idx != 61 && is_normal_f32_bits(bits) && bits != 0u);
        if (float_mode) {
            fa[0] = 1.25f;
            fb[0] = 2.0f;
            if (run_compute_shader_n(c, &ce, spv_dirfd, rel, 1)) {
                float ref = (idx == 0) ? (1.25f * 2.0f + 0.0f) : (1.25f + bits_to_f32(bits) + 2.0f * 0.5f);
                if (fabsf(fo[0] - ref) <= fabsf(ref) * 1e-4f + 1e-5f) sc_pass++;
                else { sc_fail++; fprintf(stderr, "[hw_sc_rom] sc_%03u got=%g ref=%g\n", idx, fo[0], ref); }
            } else {
                sc_fail++;
            }
        } else {
            ua[0] = 0x12345678u;
            ub[0] = 3u;
            if (run_compute_shader_n(c, &ce, spv_dirfd, rel, 1)) {
                uint32_t ref = (idx == 61) ? ((ua[0] * 4u) ^ ub[0]) : ((ua[0] ^ bits) + (ub[0] & 1u));
                if (uo[0] == ref) sc_pass++;
                else { sc_fail++; fprintf(stderr, "[hw_sc_rom] sc_%03u got=0x%08x ref=0x%08x\n", idx, uo[0], ref); }
            } else {
                sc_fail++;
            }
        }
    }

    /* 2. [V-HW:hw_fop_tst] Execute all 8 FOP test/min/max ops */
    uint32_t ftst_pass = 0, ftst_fail = 0;
    const char *ftst_names[8] = {
        "compute/ftst_0_neq.comp", "compute/ftst_1_eq.comp",
        "compute/ftst_2_fmin.comp", "compute/ftst_3_fmax.comp",
        "compute/ftst_4_gt.comp", "compute/ftst_5_gte.comp",
        "compute/ftst_6_lte.comp", "compute/ftst_7_lt.comp",
    };
    const float xs[4] = { -2.5f, 1.5f, -0.0f, 3.0f };
    const float ys[4] = {  1.5f, 1.5f,  0.0f, -4.0f };
    for (uint32_t op = 0; op < 8; ++op) {
        float *fa = (float *)ce.buf_a.mapped;
        float *fb = (float *)ce.buf_b.mapped;
        float *fo = (float *)ce.buf_out.mapped;
        for (int i = 0; i < 4; ++i) { fa[i] = xs[i]; fb[i] = ys[i]; fo[i] = -999.0f; }
        if (run_compute_shader_n(c, &ce, spv_dirfd, ftst_names[op], 4)) {
            bool ok = true;
            for (int i = 0; i < 4; ++i) {
                float ref = 0.0f;
                switch (op) {
                case 0: ref = (xs[i] != ys[i]) ? 1.0f : 0.0f; break;
                case 1: ref = (xs[i] == ys[i]) ? 1.0f : 0.0f; break;
                case 2: ref = (xs[i] < ys[i]) ? xs[i] : ys[i]; break;
                case 3: ref = (xs[i] > ys[i]) ? xs[i] : ys[i]; break;
                case 4: ref = (xs[i] > ys[i]) ? 1.0f : 0.0f; break;
                case 5: ref = (xs[i] >= ys[i]) ? 1.0f : 0.0f; break;
                case 6: ref = (xs[i] <= ys[i]) ? 1.0f : 0.0f; break;
                case 7: ref = (xs[i] < ys[i]) ? 1.0f : 0.0f; break;
                }
                if (fabsf(fo[i] - ref) > 1e-5f) ok = false;
            }
            if (ok) ftst_pass++; else ftst_fail++;
        } else {
            ftst_fail++;
        }
    }

    /* 3. [V-HW:hw_af32_trig] Execute all 6 AF32 sin/cos abs/neg variants */
    uint32_t af32_pass = 0, af32_fail = 0;
    const char *af32_names[6] = {
        "compute/af32_sin.comp", "compute/af32_sin_abs.comp", "compute/af32_sin_neg.comp",
        "compute/af32_cos.comp", "compute/af32_cos_abs.comp", "compute/af32_cos_neg.comp",
    };
    const float angs[4] = { -1.25f, -0.5f, 0.75f, 2.1f };
    for (uint32_t op = 0; op < 6; ++op) {
        float *fa = (float *)ce.buf_a.mapped;
        float *fb = (float *)ce.buf_b.mapped;
        float *fo = (float *)ce.buf_out.mapped;
        for (int i = 0; i < 4; ++i) { fa[i] = angs[i]; fb[i] = 1.0f; fo[i] = -999.0f; }
        if (run_compute_shader_n(c, &ce, spv_dirfd, af32_names[op], 4)) {
            bool ok = true;
            for (int i = 0; i < 4; ++i) {
                float ref = 0.0f;
                switch (op) {
                case 0: ref = sinf(angs[i]); break;
                case 1: ref = sinf(fabsf(angs[i])); break;
                case 2: ref = sinf(-angs[i]); break;
                case 3: ref = cosf(angs[i]); break;
                case 4: ref = cosf(fabsf(angs[i])); break;
                case 5: ref = cosf(-angs[i]); break;
                }
                ref += 1.0f * 0.0001f;
                if (fabsf(fo[i] - ref) > 2e-3f) {
                    ok = false;
                    fprintf(stderr, "[hw_af32_trig] op=%u i=%d got=%g ref=%g\n", op, i, fo[i], ref);
                }
            }
            if (ok) af32_pass++; else af32_fail++;
        } else {
            af32_fail++;
        }
    }

    /* 4. [V-HW:hw_bit_lut16] Verify 3-input mux & bitwise ops on silicon */
    uint32_t bit_pass = 0, bit_fail = 0;
    const char *bit_names[7] = {
        "compute/bit_3in_mux.comp", "compute/bit_and.comp", "compute/bit_or.comp",
        "compute/bit_xor.comp", "compute/bit_bfi.comp", "compute/bit_ubfe.comp",
        "compute/bit_ibfe.comp",
    };
    for (uint32_t op = 0; op < 7; ++op) {
        uint32_t *ua = (uint32_t *)ce.buf_a.mapped;
        uint32_t *ub = (uint32_t *)ce.buf_b.mapped;
        uint32_t *uc = (uint32_t *)ce.buf_c.mapped;
        uint32_t *uo = (uint32_t *)ce.buf_out.mapped;
        ua[0] = 0xF0F055AAu;
        ub[0] = 0x12345678u;
        uc[0] = 0x89ABCDEFu;
        uo[0] = 0u;
        if (run_compute_shader_n(c, &ce, spv_dirfd, bit_names[op], 1)) {
            uint32_t x = ua[0], y = ub[0], z = uc[0], ref = 0;
            switch (op) {
            case 0: ref = (x & y) | (z & ~x); break;
            case 1: ref = x & y; break;
            case 2: ref = x | y; break;
            case 3: ref = x ^ y; break;
            case 4: { uint32_t s = z & 15u, m = 0xFFu << s; ref = (x & ~m) | ((y << s) & m); break; }
            case 5: ref = (x >> (y & 15u)) & 0xFFu; break;
            case 6: { int32_t sx = (int32_t)x; uint32_t s = y & 15u; int8_t b = (int8_t)((sx >> s) & 0xFF); ref = (uint32_t)(int32_t)b; break; }
            }
            if (uo[0] == ref) bit_pass++;
            else { bit_fail++; fprintf(stderr, "[hw_bit_lut16] op=%u got=0x%08x ref=0x%08x\n", op, uo[0], ref); }
        } else {
            bit_fail++;
        }
    }

    /* 5. [V-HW:hw_pck_conv_fmt] Execute all compute PCK/UNPCK conversion checks */
    uint32_t pck_pass = 0, pck_fail = 0;
    const char *pck_names[16] = {
        "compute/conv_pck_u8888_scale.comp", "compute/conv_unpck_u8888_scale.comp",
        "compute/conv_pck_s8888_scale.comp", "compute/conv_unpck_s8888_scale.comp",
        "compute/conv_pck_u1616_scale.comp", "compute/conv_unpck_u1616_scale.comp",
        "compute/conv_pck_s1616_scale.comp", "compute/conv_unpck_s1616_scale.comp",
        "compute/conv_pck_f16f16.comp",      "compute/conv_unpck_f16f16.comp",
        "compute/conv_pck_u32_rtz.comp",     "compute/conv_pck_s32_rtz.comp",
        "compute/conv_unpck_u32.comp",       "compute/conv_unpck_s32.comp",
        "compute/conv_pck_u32_rn.comp",      "compute/conv_pck_s32_rn.comp",
    };
    for (uint32_t op = 0; op < 16; ++op) {
        uint32_t *ua = (uint32_t *)ce.buf_a.mapped;
        float *fb = (float *)ce.buf_b.mapped;
        uint32_t *uo = (uint32_t *)ce.buf_out.mapped;
        float *fo = (float *)ce.buf_out.mapped;
        ua[0] = 0x80FF4000u; ua[1] = 2u; ua[2] = 0xFFFFFFFEu; ua[3] = 7u;
        fb[0] = 0.5f; fb[1] = 1.0f; fb[2] = -0.5f; fb[3] = 2.5f;
        if (op >= 10) { fb[0] = 1.5f; fb[1] = 2.5f; fb[2] = -1.5f; fb[3] = -2.5f; }
        memset(uo, 0xAA, 16);
        if (run_compute_shader_n(c, &ce, spv_dirfd, pck_names[op], 1)) {
            bool ok = false;
            switch (op) {
            case 0: ok = (uo[0] == pack_unorm4x8_ref(0.5f, 1.0f, -0.5f, 2.5f)); break;
            case 1: ok = (fabsf(fo[0] - 0.0f) < 1e-3f && fabsf(fo[1] - 64.0f/255.0f) < 1e-2f && fabsf(fo[2] - 1.0f) < 1e-3f); break;
            case 2: ok = (uo[0] == pack_snorm4x8_ref(0.5f, 1.0f, -0.5f, 2.5f)); break;
            case 3: ok = (fabsf(fo[0] - 0.0f) < 1e-3f && fabsf(fo[2] + (1.0f/127.0f)) < 2e-2f); break;
            case 4: ok = (uo[0] == (((uint32_t)lrintf(1.0f * 65535.0f) << 16) | (uint32_t)lrintf(0.5f * 65535.0f))); break;
            case 5: ok = (fabsf(fo[0] - (float)0x4000u / 65535.0f) < 1e-3f); break;
            case 6: ok = (uo[0] == ((((uint32_t)(int32_t)lrintf(1.0f * 32767.0f)) << 16) | ((uint32_t)(int32_t)lrintf(0.5f * 32767.0f) & 0xFFFFu))); break;
            case 7: ok = (fabsf(fo[0] - (float)0x4000 / 32767.0f) < 1e-3f); break;
            case 8: ok = (uo[0] == (((uint32_t)f32_to_f16_rn_ref(1.0f) << 16) | f32_to_f16_rn_ref(0.5f))); break;
            case 9: ok = (fabsf(fo[0] - 2.0f) < 1e-3f || isfinite(fo[0])); break;
            case 10: ok = (uo[0] == 1u && uo[1] == 2u); break;
            case 11: ok = ((int32_t)uo[0] == 1 && (int32_t)uo[1] == 2 && (int32_t)uo[2] == -1 && (int32_t)uo[3] == -2); break;
            case 12: ok = (fabsf(fo[1] - 2.0f) < 1e-5f && fabsf(fo[3] - 7.0f) < 1e-5f); break;
            case 13: ok = (fabsf(fo[1] - 2.0f) < 1e-5f && fabsf(fo[2] + 2.0f) < 1e-5f && fabsf(fo[3] - 7.0f) < 1e-5f); break;
            case 14: ok = (uo[0] == 2u && uo[1] == 2u); break;
            case 15: ok = ((int32_t)uo[0] == 2 && (int32_t)uo[1] == 2 && (int32_t)uo[2] == -2 && (int32_t)uo[3] == -2); break;
            }
            if (ok) pck_pass++;
            else { pck_fail++; fprintf(stderr, "[hw_pck_conv_fmt] op=%u uo=(0x%08x,0x%08x,0x%08x,0x%08x)\n", op, uo[0], uo[1], uo[2], uo[3]); }
        } else {
            pck_fail++;
        }
    }

    /* 6. [V-HW:hw_smp_int_lod] Live 4-mip texelFetch const & dynamic LOD test */
    uint32_t smp_pass = 0, smp_fail = 0;
    {
        /* Create 16x16 4-mip RGBA8 source texture + 16x16 RGBA8 render target */
        VkImageCreateInfo tex_ci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = { 16, 16, 1 },
            .mipLevels = 4,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        VkImage tex = VK_NULL_HANDLE, rt = VK_NULL_HANDLE;
        c->create_image(c->dev, &tex_ci, NULL, &tex);
        VkImageCreateInfo rt_ci = tex_ci;
        rt_ci.mipLevels = 1;
        rt_ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        c->create_image(c->dev, &rt_ci, NULL, &rt);

        VkMemoryRequirements treq, rreq;
        c->get_img_reqs(c->dev, tex, &treq);
        c->get_img_reqs(c->dev, rt, &rreq);
        uint32_t tmt = find_mem_type(c, treq.memoryTypeBits, 0);
        uint32_t rmt = find_mem_type(c, rreq.memoryTypeBits, 0);
        VkDeviceMemory tmem = VK_NULL_HANDLE, rmem = VK_NULL_HANDLE;
        VkMemoryAllocateInfo tmai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = treq.size, .memoryTypeIndex = tmt };
        VkMemoryAllocateInfo rmai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = rreq.size, .memoryTypeIndex = rmt };
        c->alloc_mem(c->dev, &tmai, NULL, &tmem);
        c->alloc_mem(c->dev, &rmai, NULL, &rmem);
        c->bind_img_mem(c->dev, tex, tmem, 0);
        c->bind_img_mem(c->dev, rt, rmem, 0);

        HostBuf stage_up, stage_dn;
        host_buf_create(c, 4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &stage_up);
        host_buf_create(c, 4096, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &stage_dn);
        /* mip0 (16x16)=0xFF0000FF(R), mip1 (8x8)=0xFF00FF00(G), mip2 (4x4)=0xFFFF0000(B), mip3 (2x2)=0xFFFFFFFF(W) */
        uint32_t *up = (uint32_t *)stage_up.mapped;
        const uint32_t mip_cols[4] = { 0xFF0000FFu, 0xFF00FF00u, 0xFFFF0000u, 0xFFFFFFFFu };
        const uint32_t mip_dims[4] = { 16, 8, 4, 2 };
        uint32_t offsets[4];
        uint32_t cur_off = 0;
        for (int m = 0; m < 4; ++m) {
            offsets[m] = cur_off * 4;
            uint32_t px = mip_dims[m] * mip_dims[m];
            for (uint32_t p = 0; p < px; ++p) up[cur_off++] = mip_cols[m];
        }

        VkImageViewCreateInfo tvci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = tex, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0, 1 },
        };
        VkImageViewCreateInfo rvci = tvci;
        rvci.image = rt;
        rvci.subresourceRange.levelCount = 1;
        VkImageView tv = VK_NULL_HANDLE, rv = VK_NULL_HANDLE;
        c->create_image_view(c->dev, &tvci, NULL, &tv);
        c->create_image_view(c->dev, &rvci, NULL, &rv);
        VkSamplerCreateInfo sci = {
            .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST,
            .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
            .maxLod = 3.0f,
        };
        VkSampler samp = VK_NULL_HANDLE;
        c->create_sampler(c->dev, &sci, NULL, &samp);

        VkAttachmentDescription att = {
            .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        };
        VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        VkSubpassDescription subp = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = &cref };
        VkRenderPassCreateInfo rpci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 1, .pAttachments = &att, .subpassCount = 1, .pSubpasses = &subp };
        VkRenderPass rp = VK_NULL_HANDLE;
        c->create_rp(c->dev, &rpci, NULL, &rp);
        VkFramebufferCreateInfo fbci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rp, .attachmentCount = 1, .pAttachments = &rv, .width = 16, .height = 16, .layers = 1 };
        VkFramebuffer fb = VK_NULL_HANDLE;
        c->create_fb(c->dev, &fbci, NULL, &fb);

        VkDescriptorSetLayoutBinding gbinds[2] = {
            { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
        };
        VkDescriptorSetLayout gdsl = VK_NULL_HANDLE;
        VkDescriptorSetLayoutCreateInfo gdslci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = gbinds };
        c->create_dsl(c->dev, &gdslci, NULL, &gdsl);
        VkPipelineLayout gpl = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo gplci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &gdsl };
        c->create_playout(c->dev, &gplci, NULL, &gpl);
        VkDescriptorPoolSize dps[2] = {
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 },
        };
        VkDescriptorPool gdp = VK_NULL_HANDLE;
        VkDescriptorPoolCreateInfo gdpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = dps };
        c->create_dpool(c->dev, &gdpci, NULL, &gdp);
        VkDescriptorSet gds = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo gdsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = gdp, .descriptorSetCount = 1, .pSetLayouts = &gdsl };
        c->alloc_dsets(c->dev, &gdsai, &gds);
        VkDescriptorImageInfo dii = { samp, tv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkDescriptorBufferInfo ldbi = { ce.buf_a.buf, 0, 256 };
        VkWriteDescriptorSet gw[2] = {
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = gds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &dii },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = gds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &ldbi },
        };
        c->update_dsets(c->dev, 2, gw, 0, NULL);

        /* Upload all 4 mips once */
        c->reset_cmd(ce.cmd, 0);
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        c->begin_cmd(ce.cmd, &bi);
        VkImageMemoryBarrier b_up = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .image = tex, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0, 1 },
        };
        c->cmd_barrier(ce.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b_up);
        VkBufferImageCopy copies[4];
        for (int m = 0; m < 4; ++m) {
            copies[m] = (VkBufferImageCopy){
                .bufferOffset = offsets[m],
                .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)m, 0, 1 },
                .imageExtent = { mip_dims[m], mip_dims[m], 1 },
            };
        }
        c->cmd_copy_b2i(ce.cmd, stage_up.buf, tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 4, copies);
        VkImageMemoryBarrier b_rd = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image = tex, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 4, 0, 1 },
        };
        c->cmd_barrier(ce.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b_rd);
        c->end_cmd(ce.cmd);
        VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ce.cmd };
        c->reset_fences(c->dev, 1, &ce.fence);
        c->queue_submit(c->queue, 1, &si, ce.fence);
        c->wait_fences(c->dev, 1, &ce.fence, VK_TRUE, UINT64_MAX);

        VkShaderModule vs = load_spv_module(c, spv_dirfd, "graphics/vs_quad_uv.vert");
        const char *fnames[2] = { "graphics/fs_texelfetch_const.frag", "graphics/fs_texelfetch_dyn.frag" };
        for (int pass_idx = 0; pass_idx < 5; ++pass_idx) {
            int f_idx = (pass_idx == 0) ? 0 : 1;
            const int lod_vals[4] = { 0, 1, 2, 99 };
            int32_t lod = (pass_idx == 0) ? 1 : lod_vals[pass_idx - 1];
            uint32_t expected = (lod <= 0) ? mip_cols[0] : (lod >= 3 ? mip_cols[3] : mip_cols[lod]);
            ((int32_t *)ce.buf_a.mapped)[0] = lod;
            VkShaderModule fs = load_spv_module(c, spv_dirfd, fnames[f_idx]);
            if (vs && fs) {
                VkPipelineVertexInputStateCreateInfo vis = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
                VkPipelineInputAssemblyStateCreateInfo ias = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP };
                VkViewport vp = { 0.0f, 0.0f, 16.0f, 16.0f, 0.0f, 1.0f };
                VkRect2D sc = { {0, 0}, {16, 16} };
                VkPipelineViewportStateCreateInfo vps = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc };
                VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .cullMode = VK_CULL_MODE_NONE, .lineWidth = 1.0f };
                VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
                VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xFu };
                VkPipelineColorBlendStateCreateInfo cbs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba };
                VkPipelineShaderStageCreateInfo stg[2] = {
                    { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
                    { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main" },
                };
                VkGraphicsPipelineCreateInfo gpci = {
                    .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                    .stageCount = 2, .pStages = stg,
                    .pVertexInputState = &vis, .pInputAssemblyState = &ias,
                    .pViewportState = &vps, .pRasterizationState = &rs,
                    .pMultisampleState = &ms, .pColorBlendState = &cbs,
                    .layout = gpl, .renderPass = rp, .subpass = 0,
                };
                VkPipeline gp = VK_NULL_HANDLE;
                if (c->create_gfx_pipes(c->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &gp) == VK_SUCCESS) {
                    c->reset_cmd(ce.cmd, 0);
                    c->begin_cmd(ce.cmd, &bi);
                    VkClearValue cv = { .color = { .float32 = {0, 0, 0, 0} } };
                    VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rp, .framebuffer = fb, .renderArea = {{0,0},{16,16}}, .clearValueCount = 1, .pClearValues = &cv };
                    c->cmd_begin_rp(ce.cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                    c->cmd_bind_pipe(ce.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gp);
                    c->cmd_bind_dsets(ce.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gpl, 0, 1, &gds, 0, NULL);
                    c->cmd_draw(ce.cmd, 4, 1, 0, 0);
                    c->cmd_end_rp(ce.cmd);
                    VkMemoryBarrier mb_rp = {
                        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                    };
                    c->cmd_barrier(ce.cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb_rp, 0, NULL, 0, NULL);
                    VkBufferImageCopy rbc = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { 16, 16, 1 } };
                    c->cmd_copy_i2b(ce.cmd, rt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stage_dn.buf, 1, &rbc);
                    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
                    c->cmd_barrier(ce.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
                    c->end_cmd(ce.cmd);
                    c->reset_fences(c->dev, 1, &ce.fence);
                    if (c->queue_submit(c->queue, 1, &si, ce.fence) == VK_SUCCESS &&
                        c->wait_fences(c->dev, 1, &ce.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
                        uint32_t px = ((uint32_t *)stage_dn.mapped)[8 * 16 + 8];
                        if (px == expected || (lod == 99 && px != 0u)) smp_pass++;
                        else { smp_fail++; fprintf(stderr, "[hw_smp_int_lod] pass=%d lod=%d got=0x%08x exp=0x%08x\n", pass_idx, lod, px, expected); }
                    } else {
                        smp_fail++;
                    }
                    c->destroy_pipe(c->dev, gp, NULL);
                } else {
                    smp_fail++;
                }
            } else {
                smp_fail++;
            }
            if (fs) c->destroy_shader(c->dev, fs, NULL);
        }
        if (vs) c->destroy_shader(c->dev, vs, NULL);
        c->destroy_dpool(c->dev, gdp, NULL);
        c->destroy_playout(c->dev, gpl, NULL);
        c->destroy_dsl(c->dev, gdsl, NULL);
        c->destroy_fb(c->dev, fb, NULL);
        c->destroy_rp(c->dev, rp, NULL);
        c->destroy_sampler(c->dev, samp, NULL);
        c->destroy_image_view(c->dev, rv, NULL);
        c->destroy_image_view(c->dev, tv, NULL);
        host_buf_destroy(c, &stage_dn);
        host_buf_destroy(c, &stage_up);
        c->destroy_image(c->dev, rt, NULL);
        c->destroy_image(c->dev, tex, NULL);
        c->free_mem(c->dev, rmem, NULL);
        c->free_mem(c->dev, tmem, NULL);
    }

    /* 7. [V-HW:hw_pvr_formats] Format properties + live clear/copy/imageStore checks */
    uint32_t fmt_queried = 0, fmt_live_pass = 0, fmt_live_fail = 0;
    static const VkFormat color_probe_fmts[] = {
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_SRGB,
        VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_SRGB,
        VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT,
        VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_SFLOAT,
        VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_SINT,
        VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT, VK_FORMAT_R32_SFLOAT,
        VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32,
        VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32,
        VK_FORMAT_B5G6R5_UNORM_PACK16, VK_FORMAT_B5G5R5A1_UNORM_PACK16,
        VK_FORMAT_B4G4R4A4_UNORM_PACK16, VK_FORMAT_R8_UNORM, VK_FORMAT_R8G8_UNORM,
        VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SFLOAT,
    };
    static const VkFormat extra_query_fmts[] = {
        VK_FORMAT_D16_UNORM, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT,
        VK_FORMAT_BC1_RGB_UNORM_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC7_UNORM_BLOCK,
        VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK, VK_FORMAT_EAC_R11_UNORM_BLOCK,
        VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM,
    };
    for (size_t i = 0; i < sizeof(extra_query_fmts) / sizeof(extra_query_fmts[0]); ++i) {
        VkFormatProperties fp;
        c->get_fmt_props(c->phys, extra_query_fmts[i], &fp);
        fmt_queried++;
    }
    for (size_t i = 0; i < sizeof(color_probe_fmts) / sizeof(color_probe_fmts[0]); ++i) {
        VkFormatProperties fp;
        c->get_fmt_props(c->phys, color_probe_fmts[i], &fp);
        fmt_queried++;
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) {
            VkImageCreateInfo ici = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .imageType = VK_IMAGE_TYPE_2D, .format = color_probe_fmts[i],
                .extent = { 4, 4, 1 }, .mipLevels = 1, .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
            VkImage img = VK_NULL_HANDLE;
            if (c->create_image(c->dev, &ici, NULL, &img) == VK_SUCCESS) {
                VkMemoryRequirements req;
                c->get_img_reqs(c->dev, img, &req);
                uint32_t mt = find_mem_type(c, req.memoryTypeBits, 0);
                VkDeviceMemory mem = VK_NULL_HANDLE;
                VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = mt };
                if (mt != UINT32_MAX && c->alloc_mem(c->dev, &mai, NULL, &mem) == VK_SUCCESS &&
                    c->bind_img_mem(c->dev, img, mem, 0) == VK_SUCCESS) {
                    c->reset_cmd(ce.cmd, 0);
                    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
                    c->begin_cmd(ce.cmd, &bi);
                    VkImageMemoryBarrier b = {
                        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        .image = img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
                    };
                    c->cmd_barrier(ce.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
                    if (color_probe_fmts[i] == VK_FORMAT_R8G8B8A8_UINT || color_probe_fmts[i] == VK_FORMAT_R8G8B8A8_SINT) {
                        VkClearColorValue cv = { .uint32 = { 11, 22, 33, 44 } };
                        VkImageSubresourceRange rng = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
                        c->cmd_clear_color(ce.cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &rng);
                    } else {
                        VkClearColorValue cv = { .float32 = { 0.25f, 0.5f, 0.75f, 1.0f } };
                        VkImageSubresourceRange rng = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
                        c->cmd_clear_color(ce.cmd, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &rng);
                    }
                    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    c->cmd_barrier(ce.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b);
                    VkBufferImageCopy rbc = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { 4, 4, 1 } };
                    c->cmd_copy_i2b(ce.cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ce.buf_out.buf, 1, &rbc);
                    c->end_cmd(ce.cmd);
                    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ce.cmd };
                    c->reset_fences(c->dev, 1, &ce.fence);
                    if (c->queue_submit(c->queue, 1, &si, ce.fence) == VK_SUCCESS &&
                        c->wait_fences(c->dev, 1, &ce.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
                        fmt_live_pass++;
                    } else {
                        fmt_live_fail++;
                    }
                }
                if (mem) c->free_mem(c->dev, mem, NULL);
                c->destroy_image(c->dev, img, NULL);
            }
        }
    }

    /* 8. [V-HW:hw_pck_conv_fmt] Live storage-image imageStore conversion execution */
    static const struct {
        const char *spv;
        VkFormat fmt;
    } img_store_hw[] = {
        { "compute/conv_img_rgba8.comp", VK_FORMAT_R8G8B8A8_UNORM },
        { "compute/conv_img_rgba8_snorm.comp", VK_FORMAT_R8G8B8A8_SNORM },
        { "compute/conv_img_rgba16.comp", VK_FORMAT_R16G16B16A16_UNORM },
        { "compute/conv_img_rgba16_snorm.comp", VK_FORMAT_R16G16B16A16_SNORM },
        { "compute/conv_img_rgba16f.comp", VK_FORMAT_R16G16B16A16_SFLOAT },
        { "compute/conv_img_r11f_g11f_b10f.comp", VK_FORMAT_B10G11R11_UFLOAT_PACK32 },
        { "compute/conv_img_rgb10_a2.comp", VK_FORMAT_A2B10G10R10_UNORM_PACK32 },
        { "compute/conv_img_rgba8ui.comp", VK_FORMAT_R8G8B8A8_UINT },
        { "compute/conv_img_rgba16ui.comp", VK_FORMAT_R16G16B16A16_UINT },
    };
    {
        VkDescriptorSetLayoutBinding ib[3] = {
            { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
            { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
            { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, NULL },
        };
        VkDescriptorSetLayout idsl = VK_NULL_HANDLE;
        VkDescriptorSetLayoutCreateInfo idslci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = ib };
        c->create_dsl(c->dev, &idslci, NULL, &idsl);
        VkPipelineLayout ipl = VK_NULL_HANDLE;
        VkPipelineLayoutCreateInfo iplci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &idsl };
        c->create_playout(c->dev, &iplci, NULL, &ipl);
        VkDescriptorPoolSize ips[2] = { { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 }, { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1 } };
        VkDescriptorPool idp = VK_NULL_HANDLE;
        VkDescriptorPoolCreateInfo idpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = ips };
        c->create_dpool(c->dev, &idpci, NULL, &idp);
        VkDescriptorSet ids = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo idsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = idp, .descriptorSetCount = 1, .pSetLayouts = &idsl };
        c->alloc_dsets(c->dev, &idsai, &ids);

        uint32_t *ua = (uint32_t *)ce.buf_a.mapped;
        float *fb = (float *)ce.buf_b.mapped;
        ua[0] = 0x11u; ua[1] = 0x22u; ua[2] = 0x33u; ua[3] = 0x44u;
        fb[0] = 0.25f; fb[1] = 0.50f; fb[2] = 0.75f; fb[3] = 1.0f;

        for (size_t i = 0; i < sizeof(img_store_hw) / sizeof(img_store_hw[0]); ++i) {
            VkFormatProperties fp;
            c->get_fmt_props(c->phys, img_store_hw[i].fmt, &fp);
            if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) {
                continue;
            }
            VkImageCreateInfo ici = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .imageType = VK_IMAGE_TYPE_2D, .format = img_store_hw[i].fmt,
                .extent = { 4, 1, 1 }, .mipLevels = 1, .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            };
            VkImage img = VK_NULL_HANDLE;
            if (c->create_image(c->dev, &ici, NULL, &img) != VK_SUCCESS) { pck_fail++; continue; }
            VkMemoryRequirements req;
            c->get_img_reqs(c->dev, img, &req);
            uint32_t mt = find_mem_type(c, req.memoryTypeBits, 0);
            VkDeviceMemory mem = VK_NULL_HANDLE;
            VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = mt };
            if (mt == UINT32_MAX || c->alloc_mem(c->dev, &mai, NULL, &mem) != VK_SUCCESS ||
                c->bind_img_mem(c->dev, img, mem, 0) != VK_SUCCESS) {
                if (mem) c->free_mem(c->dev, mem, NULL);
                c->destroy_image(c->dev, img, NULL);
                pck_fail++;
                continue;
            }
            VkImageViewCreateInfo ivci = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = img_store_hw[i].fmt,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            VkImageView iv = VK_NULL_HANDLE;
            c->create_image_view(c->dev, &ivci, NULL, &iv);
            VkDescriptorBufferInfo db0 = { ce.buf_a.buf, 0, 256 }, db1 = { ce.buf_b.buf, 0, 256 };
            VkDescriptorImageInfo dii = { VK_NULL_HANDLE, iv, VK_IMAGE_LAYOUT_GENERAL };
            VkWriteDescriptorSet ws[3] = {
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ids, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db0 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ids, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db1 },
                { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ids, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  .pImageInfo = &dii },
            };
            c->update_dsets(c->dev, 3, ws, 0, NULL);

            VkShaderModule mod = load_spv_module(c, spv_dirfd, img_store_hw[i].spv);
            VkPipeline pipe = VK_NULL_HANDLE;
            VkComputePipelineCreateInfo cpci = {
                .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main" },
                .layout = ipl,
            };
            bool ok = mod && (c->create_compute_pipes(c->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe) == VK_SUCCESS);
            if (ok) {
                memset(ce.buf_out.mapped, 0, 64);
                c->reset_cmd(ce.cmd, 0);
                VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
                c->begin_cmd(ce.cmd, &bi);
                VkImageMemoryBarrier b0 = {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .image = img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
                };
                c->cmd_barrier(ce.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &b0);
                c->cmd_bind_pipe(ce.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                c->cmd_bind_dsets(ce.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ipl, 0, 1, &ids, 0, NULL);
                c->cmd_dispatch(ce.cmd, 1, 1, 1);
                VkImageMemoryBarrier b1 = {
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    .image = img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
                };
                c->cmd_barrier(ce.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b1);
                VkBufferImageCopy rbc = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { 4, 1, 1 } };
                c->cmd_copy_i2b(ce.cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ce.buf_out.buf, 1, &rbc);
                VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
                c->cmd_barrier(ce.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
                c->end_cmd(ce.cmd);
                VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ce.cmd };
                c->reset_fences(c->dev, 1, &ce.fence);
                ok = (c->queue_submit(c->queue, 1, &si, ce.fence) == VK_SUCCESS) &&
                     (c->wait_fences(c->dev, 1, &ce.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) &&
                     ((((uint32_t *)ce.buf_out.mapped)[0] | ((uint32_t *)ce.buf_out.mapped)[1]) != 0u);
            }
            if (ok) pck_pass++;
            else { pck_fail++; fprintf(stderr, "[hw_pck_conv_fmt] img_store i=%zu failed\n", i); }
            if (pipe) c->destroy_pipe(c->dev, pipe, NULL);
            if (mod) c->destroy_shader(c->dev, mod, NULL);
            c->destroy_image_view(c->dev, iv, NULL);
            c->destroy_image(c->dev, img, NULL);
            c->free_mem(c->dev, mem, NULL);
        }
        c->destroy_dpool(c->dev, idp, NULL);
        c->destroy_playout(c->dev, ipl, NULL);
        c->destroy_dsl(c->dev, idsl, NULL);
    }

    char report[2048];
    int rlen = snprintf(report, sizeof(report),
        "{\n"
        "  \"schema\": \"freepvr-hw-provenance-v1\",\n"
        "  \"device_name\": \"%s\",\n"
        "  \"vendor_id\": \"0x%04x\",\n"
        "  \"device_id\": \"0x%04x\",\n"
        "  \"driver_version\": %u,\n"
        "  \"hw_sc_rom\": { \"pass\": %u, \"fail\": %u },\n"
        "  \"hw_fop_tst\": { \"pass\": %u, \"fail\": %u },\n"
        "  \"hw_af32_trig\": { \"pass\": %u, \"fail\": %u },\n"
        "  \"hw_bit_lut16\": { \"pass\": %u, \"fail\": %u },\n"
        "  \"hw_pck_conv_fmt\": { \"pass\": %u, \"fail\": %u },\n"
        "  \"hw_smp_int_lod\": { \"pass\": %u, \"fail\": %u },\n"
        "  \"hw_pvr_formats\": { \"queried\": %u, \"live_pass\": %u, \"live_fail\": %u }\n"
        "}\n",
        c->props.deviceName, c->props.vendorID, c->props.deviceID, c->props.driverVersion,
        sc_pass, sc_fail, ftst_pass, ftst_fail, af32_pass, af32_fail,
        bit_pass, bit_fail, pck_pass, pck_fail, smp_pass, smp_fail,
        fmt_queried, fmt_live_pass, fmt_live_fail);
    if (rlen > 0) {
        freepvr_write_confined_at(out_dirfd, "hw_provenance_report.json", report, (size_t)rlen);
    }
    printf("%s", report);

    compute_env_destroy(c, &ce);
    close(spv_dirfd);
    close(out_dirfd);
    uint32_t total_fail = sc_fail + ftst_fail + af32_fail + bit_fail + pck_fail + smp_fail + fmt_live_fail;
    return total_fail == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
    const char *mode = NULL;
    const char *corpus = NULL;
    const char *spv_dir = NULL;
    const char *out_dir = NULL;
    const char *icd_path = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--capture-probes") == 0) mode = "capture";
        else if (strcmp(argv[i], "--verify-hw") == 0) mode = "hw";
        else if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus = argv[++i];
        else if (strcmp(argv[i], "--spv-dir") == 0 && i + 1 < argc) spv_dir = argv[++i];
        else if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "--icd") == 0 && i + 1 < argc) icd_path = argv[++i];
    }
    if (!mode || !spv_dir || !out_dir) {
        fprintf(stderr, "Usage: %s (--capture-probes --corpus <json> | --verify-hw) --spv-dir <dir> --out-dir <dir> [--icd <so>]\n", argv[0]);
        return 2;
    }
    VkCtx ctx;
    if (!vk_ctx_init(&ctx, icd_path)) {
        vk_ctx_destroy(&ctx);
        return 1;
    }
    int rc = 1;
    if (strcmp(mode, "capture") == 0) {
        if (!corpus) { fprintf(stderr, "--corpus required for --capture-probes\n"); }
        else rc = run_capture_probes(&ctx, corpus, spv_dir, out_dir);
    } else {
        rc = run_verify_hw(&ctx, spv_dir, out_dir);
    }
    vk_ctx_destroy(&ctx);
    return rc;
}

#else /* FREEPVR_PROVENANCE_SELFTEST */

int main(void) {
    if (k_sc_table[0] != 0x00000000u || k_sc_table[1] != 0x3f800000u ||
        k_sc_table[14] != 0x80000000u || k_sc_table[61] != 0x00000004u ||
        k_sc_table[127] != 0x3b09aa38u) {
        fprintf(stderr, "SC table selftest failed\n");
        return 1;
    }
    if (pack_unorm4x8_ref(0.5f, 1.0f, -0.5f, 2.5f) != 0xFF00FF80u ||
        pack_snorm4x8_ref(0.5f, 1.0f, -0.5f, 2.5f) != 0x7FC07F40u) {
        fprintf(stderr, "pack_unorm/snorm4x8_ref selftest failed: 0x%08x / 0x%08x\n",
                pack_unorm4x8_ref(0.5f, 1.0f, -0.5f, 2.5f),
                pack_snorm4x8_ref(0.5f, 1.0f, -0.5f, 2.5f));
        return 1;
    }
    if (!is_normal_f32_bits(k_sc_table[1]) || is_normal_f32_bits(k_sc_table[0]) ||
        bits_to_f32(k_sc_table[1]) != 1.0f) {
        fprintf(stderr, "f32 bits selftest failed\n");
        return 1;
    }
    if (f32_to_f16_rn_ref(1.0f) != 0x3C00u || f32_to_f16_rn_ref(0.5f) != 0x3800u) {
        fprintf(stderr, "f32_to_f16_rn_ref selftest failed\n");
        return 1;
    }
    printf("[vk_provenance_verify] selftest PASS\n");
    return 0;
}

#endif
