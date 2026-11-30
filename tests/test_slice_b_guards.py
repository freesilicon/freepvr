#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Regression guards for Slice B packet bounds, path confinement, and capture IO."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "freecs"))

import freecs_packet_validator as freecs  # noqa: E402


class TestFreeCsPacketBounds(unittest.TestCase):
    def test_proof_vectors_still_round_trip(self) -> None:
        self.assertEqual(freecs.run_self_test(), 0)
        self.assertEqual(freecs.ppp_state_header_dword_count(0x00FF_0D87), 23)
        self.assertEqual(freecs.ppp_state_header_dword_count(0x0200_0000), 3)
        handle = freecs.pack_dce_handle_entry(0x0000_0001_2345_6780, 64)
        self.assertEqual(handle >> 32, 32)
        self.assertEqual(handle & 0xFFFFFFFF, 0x0000_0001_2345_6780 >> 3)
        va = (1 << 47) | 0x1234
        packed = freecs.pack_pbe_state_va(va)
        self.assertEqual(
            freecs.unpack_pbe_state_va(packed["state_word0"], packed["state_word1_addr_bits"]),
            va,
        )

    def test_handle_and_ppp_reject_wrap_and_empty_updates(self) -> None:
        with self.assertRaises(ValueError):
            freecs.pack_dce_handle_entry(-8, 2)
        with self.assertRaises(ValueError):
            freecs.pack_dce_handle_entry(0x80, -2)
        with self.assertRaises(ValueError):
            freecs.pack_dce_handle_entry(0x80, 2**33)
        with self.assertRaises(ValueError):
            freecs.pack_dce_handle_entry(0, 2)
        with self.assertRaises(ValueError):
            freecs.pack_dce_ppp_state_update(-4, 3)
        with self.assertRaises(ValueError):
            freecs.pack_dce_ppp_state_update(4, 0)
        empty = (0x01 << 56) | 1
        with self.assertRaises(ValueError):
            freecs.unpack_dce_ppp_state_update(empty)

    def test_ppp_header_reserved_and_wide_bits_do_not_under_count(self) -> None:
        with self.assertRaises(ValueError):
            freecs.ppp_state_header_dword_count(0x00FF_0D87 | (1 << 24))
        with self.assertRaises(ValueError):
            freecs.ppp_state_header_dword_count(0x00FF_0D87 + (1 << 32))
        with self.assertRaises(ValueError):
            freecs.ppp_state_header_dword_count(1 << 31)

    def test_pbe_va_must_round_trip(self) -> None:
        with self.assertRaises(ValueError):
            freecs.pack_pbe_state_va(1 << 45)
        with self.assertRaises(ValueError):
            freecs.pack_pbe_state_va(1 << 46)
        with self.assertRaises(ValueError):
            freecs.pack_pbe_state_va((1 << 48) | 0x1000)
        with self.assertRaises(ValueError):
            freecs.pack_pbe_state_va(-1)
        with self.assertRaises(ValueError):
            freecs.decode_texstate_sample_count(-1)


class TestCleanRoomPathConfinement(unittest.TestCase):
    def test_audit_passes_on_clean_tree(self) -> None:
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "clean-room-audit.sh")],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_audit_rejects_symlink_even_when_target_is_inside_tree(self) -> None:
        link = REPO_ROOT / "tests" / "_slice_b_readme_link"
        link.unlink(missing_ok=True)
        link.symlink_to(Path("..") / "README.md")
        try:
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "scripts" / "clean-room-audit.sh")],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertIn("symlink", proc.stderr.lower())
        finally:
            link.unlink(missing_ok=True)

    def test_audit_still_rejects_shell_outside_scripts(self) -> None:
        stray = REPO_ROOT / "tests" / "_slice_b_stray.sh"
        stray.write_text("# SPDX-License-Identifier: Apache-2.0\nexit 0\n", encoding="utf-8")
        try:
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "scripts" / "clean-room-audit.sh")],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
        finally:
            stray.unlink(missing_ok=True)


class TestPipelineCacheSweeperGuards(unittest.TestCase):
    def test_selftest_rejects_escape_and_symlink_writes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="freepvr_sweeper_") as td:
            binary = Path(td) / "sweeper_selftest"
            proc = subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-DFREEPVR_SWEEPER_SELFTEST",
                    "-o",
                    str(binary),
                    str(REPO_ROOT / "probes" / "vk_pipeline_cache_sweeper.c"),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("PASS", run.stdout)

    def test_production_translation_unit_syntax(self) -> None:
        with tempfile.TemporaryDirectory(prefix="freepvr_vkmock_") as td:
            include = Path(td) / "vulkan"
            include.mkdir()
            (include / "vulkan.h").write_text(_VULKAN_MOCK, encoding="utf-8")
            proc = subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsyntax-only",
                    "-I",
                    td,
                    str(REPO_ROOT / "probes" / "vk_pipeline_cache_sweeper.c"),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)


_VULKAN_MOCK = textwrap.dedent(
    r"""
    #ifndef FREEPVR_MOCK_VULKAN_H
    #define FREEPVR_MOCK_VULKAN_H
    #include <stddef.h>
    #include <stdint.h>
    typedef uint32_t VkFlags;
    typedef uint32_t VkBool32;
    typedef int32_t VkResult;
    typedef struct VkInstance_T *VkInstance;
    typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
    typedef struct VkDevice_T *VkDevice;
    typedef struct VkPipeline_T *VkPipeline;
    typedef struct VkPipelineCache_T *VkPipelineCache;
    typedef struct VkShaderModule_T *VkShaderModule;
    typedef struct VkPipelineLayout_T *VkPipelineLayout;
    typedef struct VkDescriptorSetLayout_T *VkDescriptorSetLayout;
    typedef struct VkPipelineBinaryKHR_T *VkPipelineBinaryKHR;
    typedef uint32_t VkPipelineCreateFlags;
    typedef uint64_t VkPipelineCreateFlags2KHR;
    #define VK_NULL_HANDLE 0
    #define VK_TRUE 1
    #define VK_FALSE 0
    #define VK_SUCCESS 0
    #define VK_UUID_SIZE 16
    #define VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR 32
    #define VK_MAKE_VERSION(a, b, c) ((((uint32_t)(a)) << 22) | (((uint32_t)(b)) << 12) | ((uint32_t)(c)))
    #define VK_API_VERSION_1_2 VK_MAKE_VERSION(1, 2, 0)
    #define VK_API_VERSION_MAJOR(v) (((uint32_t)(v) >> 22) & 0x7Fu)
    #define VK_API_VERSION_MINOR(v) (((uint32_t)(v) >> 12) & 0x3FFu)
    #define VK_API_VERSION_PATCH(v) ((uint32_t)(v) & 0xFFFu)
    #define VK_STRUCTURE_TYPE_APPLICATION_INFO 1
    #define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 2
    #define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES 3
    #define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES 4
    #define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 5
    #define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES 6
    #define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR 7
    #define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR 8
    #define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 9
    #define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO 10
    #define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO 11
    #define VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO 12
    #define VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO 13
    #define VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO 14
    #define VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO 15
    #define VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO 16
    #define VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO 17
    #define VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR 18
    #define VK_STRUCTURE_TYPE_PIPELINE_BINARY_CREATE_INFO_KHR 19
    #define VK_STRUCTURE_TYPE_PIPELINE_BINARY_HANDLES_INFO_KHR 20
    #define VK_STRUCTURE_TYPE_PIPELINE_BINARY_DATA_INFO_KHR 21
    #define VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR 22
    #define VK_STRUCTURE_TYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR 23
    #define VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR 24
    #define VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR 25
    #define VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR 26
    #define VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR 27
    #define VK_QUEUE_COMPUTE_BIT 0x00000002u
    #define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER 7
    #define VK_SHADER_STAGE_COMPUTE_BIT 0x00000020u
    #define VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR 0x00000040u
    #define VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR 0x00000080u
    #define VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR 0x80000000ull
    #define VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME "VK_KHR_pipeline_executable_properties"
    #define VK_KHR_PIPELINE_BINARY_EXTENSION_NAME "VK_KHR_pipeline_binary"
    #define VK_KHR_MAINTENANCE_5_EXTENSION_NAME "VK_KHR_maintenance5"
    typedef struct VkApplicationInfo {
        int sType; const void *pNext; const char *pApplicationName; uint32_t applicationVersion;
        const char *pEngineName; uint32_t engineVersion; uint32_t apiVersion;
    } VkApplicationInfo;
    typedef struct VkInstanceCreateInfo {
        int sType; const void *pNext; VkFlags flags; const VkApplicationInfo *pApplicationInfo;
    } VkInstanceCreateInfo;
    typedef struct VkPhysicalDeviceProperties {
        uint32_t apiVersion; uint32_t driverVersion; uint32_t vendorID; uint32_t deviceID;
        char deviceName[256]; uint8_t pipelineCacheUUID[VK_UUID_SIZE];
    } VkPhysicalDeviceProperties;
    typedef struct VkPhysicalDeviceSubgroupProperties { int sType; void *pNext; uint32_t subgroupSize; } VkPhysicalDeviceSubgroupProperties;
    typedef struct VkPhysicalDeviceDriverProperties {
        int sType; void *pNext; char driverName[256]; char driverInfo[256];
    } VkPhysicalDeviceDriverProperties;
    typedef struct VkPhysicalDeviceProperties2 {
        int sType; void *pNext; VkPhysicalDeviceProperties properties;
    } VkPhysicalDeviceProperties2;
    typedef struct VkQueueFamilyProperties { VkFlags queueFlags; } VkQueueFamilyProperties;
    typedef struct VkExtensionProperties { char extensionName[256]; uint32_t specVersion; } VkExtensionProperties;
    typedef struct VkPhysicalDeviceVulkan12Features {
        int sType; void *pNext; VkBool32 bufferDeviceAddress;
    } VkPhysicalDeviceVulkan12Features;
    typedef struct VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR {
        int sType; void *pNext; VkBool32 pipelineExecutableInfo;
    } VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR;
    typedef struct VkPhysicalDevicePipelineBinaryFeaturesKHR {
        int sType; void *pNext; VkBool32 pipelineBinaries;
    } VkPhysicalDevicePipelineBinaryFeaturesKHR;
    typedef struct VkPhysicalDeviceFeatures { VkBool32 shaderInt64; } VkPhysicalDeviceFeatures;
    typedef struct VkPhysicalDeviceFeatures2 {
        int sType; void *pNext; VkPhysicalDeviceFeatures features;
    } VkPhysicalDeviceFeatures2;
    typedef struct VkDeviceQueueCreateInfo {
        int sType; const void *pNext; VkFlags flags; uint32_t queueFamilyIndex; uint32_t queueCount;
        const float *pQueuePriorities;
    } VkDeviceQueueCreateInfo;
    typedef struct VkDeviceCreateInfo {
        int sType; const void *pNext; VkFlags flags; uint32_t queueCreateInfoCount;
        const VkDeviceQueueCreateInfo *pQueueCreateInfos; uint32_t enabledExtensionCount;
        const char *const *ppEnabledExtensionNames; const VkPhysicalDeviceFeatures *pEnabledFeatures;
    } VkDeviceCreateInfo;
    typedef struct VkDescriptorSetLayoutBinding {
        uint32_t binding; int descriptorType; uint32_t descriptorCount; VkFlags stageFlags;
    } VkDescriptorSetLayoutBinding;
    typedef struct VkDescriptorSetLayoutCreateInfo {
        int sType; const void *pNext; VkFlags flags; uint32_t bindingCount;
        const VkDescriptorSetLayoutBinding *pBindings;
    } VkDescriptorSetLayoutCreateInfo;
    typedef struct VkPushConstantRange { VkFlags stageFlags; uint32_t offset; uint32_t size; } VkPushConstantRange;
    typedef struct VkPipelineLayoutCreateInfo {
        int sType; const void *pNext; VkFlags flags; uint32_t setLayoutCount;
        const VkDescriptorSetLayout *pSetLayouts; uint32_t pushConstantRangeCount;
        const VkPushConstantRange *pPushConstantRanges;
    } VkPipelineLayoutCreateInfo;
    typedef struct VkShaderModuleCreateInfo {
        int sType; const void *pNext; VkFlags flags; size_t codeSize; const uint32_t *pCode;
    } VkShaderModuleCreateInfo;
    typedef struct VkPipelineCacheCreateInfo { int sType; const void *pNext; VkFlags flags; } VkPipelineCacheCreateInfo;
    typedef struct VkPipelineShaderStageCreateInfo {
        int sType; const void *pNext; VkFlags flags; VkFlags stage; VkShaderModule module; const char *pName;
    } VkPipelineShaderStageCreateInfo;
    typedef struct VkComputePipelineCreateInfo {
        int sType; const void *pNext; VkPipelineCreateFlags flags; VkPipelineShaderStageCreateInfo stage;
        VkPipelineLayout layout;
    } VkComputePipelineCreateInfo;
    typedef struct VkPipelineCreateFlags2CreateInfoKHR {
        int sType; const void *pNext; VkPipelineCreateFlags2KHR flags;
    } VkPipelineCreateFlags2CreateInfoKHR;
    typedef struct VkPipelineBinaryCreateInfoKHR { int sType; const void *pNext; VkPipeline pipeline; } VkPipelineBinaryCreateInfoKHR;
    typedef struct VkPipelineBinaryHandlesInfoKHR {
        int sType; const void *pNext; uint32_t pipelineBinaryCount; VkPipelineBinaryKHR *pPipelineBinaries;
    } VkPipelineBinaryHandlesInfoKHR;
    typedef struct VkPipelineBinaryDataInfoKHR {
        int sType; const void *pNext; VkPipelineBinaryKHR pipelineBinary;
    } VkPipelineBinaryDataInfoKHR;
    typedef struct VkPipelineBinaryKeyKHR {
        int sType; const void *pNext; uint32_t keySize; uint8_t key[VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR];
    } VkPipelineBinaryKeyKHR;
    typedef struct VkReleaseCapturedPipelineDataInfoKHR {
        int sType; const void *pNext; VkPipeline pipeline;
    } VkReleaseCapturedPipelineDataInfoKHR;
    typedef struct VkPipelineInfoKHR { int sType; const void *pNext; VkPipeline pipeline; } VkPipelineInfoKHR;
    typedef struct VkPipelineExecutablePropertiesKHR {
        int sType; void *pNext; char name[256]; uint32_t subgroupSize;
    } VkPipelineExecutablePropertiesKHR;
    typedef struct VkPipelineExecutableInfoKHR {
        int sType; const void *pNext; VkPipeline pipeline; uint32_t executableIndex;
    } VkPipelineExecutableInfoKHR;
    typedef struct VkPipelineExecutableInternalRepresentationKHR {
        int sType; void *pNext; char name[256]; VkBool32 isText; size_t dataSize; void *pData;
    } VkPipelineExecutableInternalRepresentationKHR;
    typedef VkResult (*PFN_vkCreatePipelineBinariesKHR)(VkDevice, const VkPipelineBinaryCreateInfoKHR *, const void *, VkPipelineBinaryHandlesInfoKHR *);
    typedef VkResult (*PFN_vkGetPipelineBinaryDataKHR)(VkDevice, const VkPipelineBinaryDataInfoKHR *, VkPipelineBinaryKeyKHR *, size_t *, void *);
    typedef void (*PFN_vkDestroyPipelineBinaryKHR)(VkDevice, VkPipelineBinaryKHR, const void *);
    typedef VkResult (*PFN_vkReleaseCapturedPipelineDataKHR)(VkDevice, const VkReleaseCapturedPipelineDataInfoKHR *, const void *);
    typedef VkResult (*PFN_vkGetPipelineExecutablePropertiesKHR)(VkDevice, const VkPipelineInfoKHR *, uint32_t *, VkPipelineExecutablePropertiesKHR *);
    typedef VkResult (*PFN_vkGetPipelineExecutableStatisticsKHR)(VkDevice, const void *, uint32_t *, void *);
    typedef VkResult (*PFN_vkGetPipelineExecutableInternalRepresentationsKHR)(VkDevice, const VkPipelineExecutableInfoKHR *, uint32_t *, VkPipelineExecutableInternalRepresentationKHR *);
    typedef void (*PFN_vkVoidFunction)(void);
    VkResult vkCreateInstance(const VkInstanceCreateInfo *, const void *, VkInstance *);
    void vkDestroyInstance(VkInstance, const void *);
    VkResult vkEnumeratePhysicalDevices(VkInstance, uint32_t *, VkPhysicalDevice *);
    void vkGetPhysicalDeviceProperties2(VkPhysicalDevice, VkPhysicalDeviceProperties2 *);
    void vkGetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
    VkResult vkEnumerateDeviceExtensionProperties(VkPhysicalDevice, const char *, uint32_t *, VkExtensionProperties *);
    void vkGetPhysicalDeviceFeatures2(VkPhysicalDevice, VkPhysicalDeviceFeatures2 *);
    VkResult vkCreateDevice(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
    void vkDestroyDevice(VkDevice, const void *);
    PFN_vkVoidFunction vkGetDeviceProcAddr(VkDevice, const char *);
    VkResult vkCreateDescriptorSetLayout(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
    void vkDestroyDescriptorSetLayout(VkDevice, VkDescriptorSetLayout, const void *);
    VkResult vkCreatePipelineLayout(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
    void vkDestroyPipelineLayout(VkDevice, VkPipelineLayout, const void *);
    VkResult vkCreateShaderModule(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
    void vkDestroyShaderModule(VkDevice, VkShaderModule, const void *);
    VkResult vkCreatePipelineCache(VkDevice, const VkPipelineCacheCreateInfo *, const void *, VkPipelineCache *);
    void vkDestroyPipelineCache(VkDevice, VkPipelineCache, const void *);
    VkResult vkCreateComputePipelines(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
    void vkDestroyPipeline(VkDevice, VkPipeline, const void *);
    VkResult vkGetPipelineCacheData(VkDevice, VkPipelineCache, size_t *, void *);
    #endif
    """
)


if __name__ == "__main__":
    unittest.main()
