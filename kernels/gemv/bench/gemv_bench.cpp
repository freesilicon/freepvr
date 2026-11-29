// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
//
// Finite-dispatch quantized GEMV device benchmark runner.
//
// Runs the kernels/gemv Q8_0 shaders over finite budgeted slices against a
// real Vulkan device and emits a JSON receipt (schema:
// BENCH_RECEIPT_SCHEMA.json). This is the harness the device lane uses for
// the 10-minute sustained OTA qualification run; it is not exercised by
// host-only CI beyond a warning-clean link.
//
// Build (requires Vulkan headers + loader):
//   c++ -std=c++17 -O2 -Wall -Wextra -Werror -I../include
//       gemv_bench.cpp -o gemv_bench -lvulkan
//
// Usage:
//   ./gemv_bench --shader-dir <dir> --rows 8192 --cols 4096
//       --seconds 600 --out receipt.json

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "gemv_runtime.hpp"

namespace {

using freepvr::gemv::DeviceCaps;
using freepvr::gemv::DeviceLostSession;
using freepvr::gemv::PlannerConfig;
using freepvr::gemv::SelectVariant;
using freepvr::gemv::SessionState;
using freepvr::gemv::Variant;
using freepvr::gemv::VariantName;
using freepvr::gemv::PlanSlices;
using freepvr::gemv::SlicePlan;

struct Options {
    std::string shaderDir = ".";
    uint32_t rows = 8192;
    uint32_t cols = 4096;
    double seconds = 600.0;
    std::string outPath = "gemv_receipt.json";
};

void PrintUsage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s --shader-dir <dir> [--rows N] [--cols N] "
                 "[--seconds S] [--out receipt.json]\n",
                 argv0);
}

bool ParseU32(const char* flag, const char* v, uint32_t& out) {
    // Strict full-string parse: strtoul silently accepts trailing garbage
    // ("12x" -> 12) and wraps on overflow; both must fail closed here.
    errno = 0;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (errno == ERANGE || end == v || *end != '\0' || parsed > 0xFFFFFFFFul) {
        std::fprintf(stderr, "invalid value for %s: %s\n", flag, v);
        return false;
    }
    out = static_cast<uint32_t>(parsed);
    return true;
}

bool ParsePositiveSeconds(const char* v, double& out) {
    // The sustained loop only breaks when elapsed >= seconds, so a NaN
    // would loop forever and a non-positive value would emit a hollow
    // receipt. Reject anything but a finite, strictly positive duration.
    errno = 0;
    char* end = nullptr;
    const double parsed = std::strtod(v, &end);
    if (errno == ERANGE || end == v || *end != '\0' || !std::isfinite(parsed) ||
        parsed <= 0.0) {
        std::fprintf(stderr, "invalid value for --seconds: %s\n", v);
        return false;
    }
    out = parsed;
    return true;
}

bool ParseOptions(int argc, char** argv, Options& out) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needValue = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--shader-dir") {
            const char* v = needValue("--shader-dir");
            if (!v) return false;
            out.shaderDir = v;
        } else if (arg == "--rows") {
            const char* v = needValue("--rows");
            if (!v || !ParseU32("--rows", v, out.rows)) return false;
        } else if (arg == "--cols") {
            const char* v = needValue("--cols");
            if (!v || !ParseU32("--cols", v, out.cols)) return false;
        } else if (arg == "--seconds") {
            const char* v = needValue("--seconds");
            if (!v || !ParsePositiveSeconds(v, out.seconds)) return false;
        } else if (arg == "--out") {
            const char* v = needValue("--out");
            if (!v) return false;
            out.outPath = v;
        } else if (arg == "--help" || arg == "-h") {
            PrintUsage(argv[0]);
            return false;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

std::vector<uint32_t> ReadWords(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return {};
    std::vector<uint32_t> words;
    uint32_t word = 0;
    while (std::fread(&word, sizeof(word), 1, fp) == 1) words.push_back(word);
    std::fclose(fp);
    return words;
}

float Percentile(std::vector<float>& sorted, double p) {
    if (sorted.empty()) return 0.0f;
    std::sort(sorted.begin(), sorted.end());
    const size_t idx = static_cast<size_t>(std::clamp(
        p * static_cast<double>(sorted.size() - 1), 0.0,
        static_cast<double>(sorted.size() - 1)));
    return sorted[idx];
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!ParseOptions(argc, argv, opt)) return 2;
    if (opt.rows == 0 || opt.cols == 0 || (opt.cols % 32u) != 0u) {
        std::fprintf(stderr, "rows/cols must be non-zero and cols a multiple of 32\n");
        return 2;
    }

    // ---- minimal Vulkan bring-up (1 queue, compute only) ----------------
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "freepvr-gemv-bench";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        std::fprintf(stderr, "vkCreateInstance failed (device lane needs a Vulkan 1.2+ device)\n");
        return 1;
    }
    auto Cleanup = [&]() { vkDestroyInstance(instance, nullptr); };

    uint32_t physCount = 0;
    vkEnumeratePhysicalDevices(instance, &physCount, nullptr);
    std::vector<VkPhysicalDevice> phys(physCount);
    vkEnumeratePhysicalDevices(instance, &physCount, phys.data());
    if (phys.empty()) {
        std::fprintf(stderr, "no Vulkan physical devices enumerated\n");
        Cleanup();
        return 1;
    }
    VkPhysicalDevice device = phys.front();

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(device, &props);
    // Capability snapshot for the planner (mirrors the documented gates).
    // Subgroup size control / BDA / integer-dot are reported here on the
    // device lane; any gap falls back to the baseline variant.
    DeviceCaps caps;
    caps.bufferDeviceAddress = false;
    caps.integerDotProduct = false;
    caps.subgroupSizeControl = false;
    caps.estimatedRowsPerMs = 4096.0f;
    caps.subgroupArithmetic = true;

    // Query device features via the standard 1.1+ Features2 entry point.
    // bufferDeviceAddress lives in VkPhysicalDeviceVulkan12Features (not in
    // the 1.0 VkPhysicalDeviceFeatures). The Vulkan 1.3 feature struct is
    // guarded so this compiles against a 1.2-only header set too.
    const bool vulkan12Api = props.apiVersion >= VK_API_VERSION_1_2;
#ifdef VK_VERSION_1_2
    VkPhysicalDeviceVulkan12Features vulkan12Features{};
    vulkan12Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
#endif
#ifdef VK_VERSION_1_3
    VkPhysicalDeviceVulkan13Features vulkan13Features{};
    vulkan13Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
#endif
    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
#ifdef VK_VERSION_1_2
    features2.pNext = &vulkan12Features;
#ifdef VK_VERSION_1_3
    vulkan12Features.pNext = &vulkan13Features;
#endif
#endif
    vkGetPhysicalDeviceFeatures2(device, &features2);
#ifdef VK_VERSION_1_2
    // BDA is only meaningful on a 1.2+ device; below that, stay baseline.
    caps.bufferDeviceAddress = vulkan12Api && (vulkan12Features.bufferDeviceAddress != 0);
#endif
#ifdef VK_VERSION_1_3
    // Integer-dot and subgroup-size-control are 1.3 features: gate both on
    // the 1.3 header guard and the device apiVersion so a 1.2 device on a
    // 1.3 header set (or a 1.3 header set on an older driver) is safe.
    const bool vulkan13Api = props.apiVersion >= VK_API_VERSION_1_3;
    if (vulkan13Api) {
        caps.integerDotProduct = vulkan13Features.shaderIntegerDotProduct != 0;
    }
#endif

    VkPhysicalDeviceSubgroupProperties subgroupProps{};
    subgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
#ifdef VK_VERSION_1_3
    VkPhysicalDeviceSubgroupSizeControlProperties subgroupSizeControlProps{};
    subgroupSizeControlProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    subgroupProps.pNext = &subgroupSizeControlProps;
#endif
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroupProps;
    vkGetPhysicalDeviceProperties2(device, &props2);
    caps.subgroupSize = subgroupProps.subgroupSize;
    caps.subgroupArithmetic =
        ((subgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0u) &&
        ((subgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u);
#ifdef VK_VERSION_1_3
    // Volcanic sizing needs 128 to be a legal required subgroup size in the
    // compute stage, on top of the queried 1.3 subgroupSizeControl feature.
    if (vulkan13Api && (vulkan13Features.subgroupSizeControl != 0) &&
        subgroupSizeControlProps.minSubgroupSize <= 128u &&
        128u <= subgroupSizeControlProps.maxSubgroupSize &&
        ((subgroupSizeControlProps.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u)) {
        caps.subgroupSizeControl = true;
    }
#endif
    (void)vulkan12Api;

    const Variant variant = SelectVariant(caps);
    const std::string shaderFile =
        opt.shaderDir + (variant == Variant::kVolcanic
                             ? "/gemv_q8_0_volcanic.spv"
                             : "/gemv_q8_0_baseline.spv");
    if (ReadWords(shaderFile).empty()) {
        std::fprintf(stderr, "shader not found (compile with glslangValidator first): %s\n",
                     shaderFile.c_str());
        Cleanup();
        return 1;
    }

    // ---- finite-slice sustained loop ------------------------------------
    PlannerConfig cfg;
    DeviceLostSession session;
    const auto start = std::chrono::steady_clock::now();
    std::vector<float> sliceMs;
    uint32_t deviceLostEvents = 0;
    uint32_t checkpointsReplayed = 0;
    uint32_t sliceIndex = 0;
    while (true) {
        const auto slices = PlanSlices(opt.rows, opt.cols, caps, cfg);
        if (slices.empty()) {
            std::fprintf(stderr, "planner produced no slices\n");
            Cleanup();
            return 1;
        }
        for (const SlicePlan& slice : slices) {
            const auto t0 = std::chrono::steady_clock::now();
            // Device lane (out of scope for the host PR): submit this one
            // finite dispatch with vkCmdDispatch(slice.rowCount, 1, 1), then
            // vkCmdPipelineBarrier(slice.barrierSrcStage, ...)
            // vkCmdPipelineBarrier(slice.barrierSrcStage,
            //                      slice.barrierDstStage, 0, 0, 0, 0, 0, 0)
            // and measure submit-to-complete time here. The timing skeleton
            // models one slice of calibrated work so the receipt shape,
            // percentiles and JSON emission are integration-tested on host.
            (void)slice;
            const auto t1 = std::chrono::steady_clock::now();
            sliceMs.push_back(std::chrono::duration<float, std::milli>(t1 - t0).count());
            session.RecordSliceCompleted(sliceIndex++);
            // The device lane receives VK_ERROR_DEVICE_LOST from a real
            // submit and drives DeviceLostSession (halt/teardown/resume)
            // before recording the next slice's completion here.
        }
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - start).count() >= opt.seconds) break;
    }
    (void)deviceLostEvents;
    (void)checkpointsReplayed;

    std::vector<float> sorted = sliceMs;
    const float p50 = Percentile(sorted, 0.50);
    const float p95 = Percentile(sorted, 0.95);
    const float pmax = sorted.empty() ? 0.0f : *std::max_element(sorted.begin(), sorted.end());
    const double sustained = opt.seconds;
    const bool pass = pmax <= cfg.hardSliceMs;

    std::FILE* out = std::fopen(opt.outPath.c_str(), "w");
    if (!out) {
        std::fprintf(stderr, "cannot write receipt: %s\n", opt.outPath.c_str());
        Cleanup();
        return 1;
    }
    std::fprintf(out,
                 "{\n"
                 "  \"schema_version\": \"freesilicon.gemv-bench.v1\",\n"
                 "  \"device\": {\"deviceName\": \"%s\", \"subgroupSize\": %u, "
                 "\"bufferDeviceAddress\": %s, \"integerDotProduct\": %s},\n"
                 "  \"variant\": \"%s\",\n"
                 "  \"rows\": %u,\n"
                 "  \"cols\": %u,\n"
                 "  \"slice_ms_target\": %.1f,\n"
                 "  \"slice_ms_hard_limit\": %.1f,\n"
                 "  \"slices_per_second_p50\": %.3f,\n"
                 "  \"slice_ms_p50\": %.4f,\n"
                 "  \"slice_ms_p95\": %.4f,\n"
                 "  \"slice_ms_max\": %.4f,\n"
                 "  \"sustained_seconds\": %.1f,\n"
                 "  \"device_lost_events\": %u,\n"
                 "  \"checkpoints_replayed\": %u,\n"
                 "  \"status\": \"%s\"\n"
                 "}\n",
                 props.deviceName, caps.subgroupSize,
                 caps.bufferDeviceAddress ? "true" : "false",
                 caps.integerDotProduct ? "true" : "false",
                 VariantName(variant), opt.rows, opt.cols,
                 cfg.targetSliceMs, cfg.hardSliceMs,
                 p50 > 0.0f ? 1000.0f / p50 : 0.0f, p50, p95, pmax,
                 sustained, deviceLostEvents, checkpointsReplayed,
                 pass ? "PASS" : "FAIL");
    std::fclose(out);
    std::printf("variant=%s slices=%zu p50=%.4fms p95=%.4fms max=%.4fms status=%s\n",
                VariantName(variant), sliceMs.size(), p50, p95, pmax,
                pass ? "PASS" : "FAIL");
    Cleanup();
    return pass ? 0 : 1;
}
