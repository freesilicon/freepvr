// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
//
// FreePVR clean-room finite-dispatch quantized GEMV runtime support.
//
// Volcanic (tile-based) GPUs give no forward-progress guarantee to
// unscheduled workgroups, so this module replaces any persistent
// workgroup-stealing scheme with FINITE dispatch slices: each slice is one
// bounded submission whose estimated cost stays under a millisecond budget,
// and slices are ordered by explicit pipeline/memory barriers. The module is
// pure host logic (no Vulkan headers): it gates the optimized variant on
// queried device capabilities, plans slices, and drives a
// VK_ERROR_DEVICE_LOST checkpoint/resume state machine that always resumes
// on the portable baseline path.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace freepvr::gemv {

// Vulkan bit aliases used by the SlicePlan barrier descriptors. Duplicated
// here (instead of including <vulkan/vulkan.h>) so the planner stays
// testable on hosts without a Vulkan SDK.
namespace vkbits {
constexpr uint32_t kStageTopOfPipe = 0x00000001u;
constexpr uint32_t kStageTransfer = 0x00001000u;
constexpr uint32_t kStageCompute = 0x00008000u;
constexpr uint32_t kAccessHostRead = 0x00000004u;
constexpr uint32_t kAccessTransferWrite = 0x00000002u;
constexpr uint32_t kAccessShaderRead = 0x00000010u;
constexpr uint32_t kAccessShaderWrite = 0x00000020u;
}  // namespace vkbits

// Vulkan guarantees maxComputeWorkGroupCount[0] >= 65535 on every conformant
// implementation. Any single vkCmdDispatch must stay within this floor no
// matter what the rows-per-ms calibration claims, so the planner caps every
// slice at this size.
constexpr uint32_t kMaxGuaranteedWorkgroups = 65535u;

enum class Variant : uint8_t { kBaseline = 0, kVolcanic = 1 };

inline const char* VariantName(Variant v) {
    switch (v) {
        case Variant::kVolcanic:
            return "volcanic-optimized";
        case Variant::kBaseline:
        default:
            return "baseline";
    }
}

// Snapshot of the device properties the optimized variant depends on. The
// caller fills this from VkPhysicalDeviceSubgroupProperties,
// VkPhysicalDeviceSubgroupSizeControlProperties, VkPhysicalDeviceFeatures
// (bufferDeviceAddress), memory-type alignment queries, and the
// VK_KHR_shader_integer_dot_product / shaderIntegerDotProduct feature.
struct DeviceCaps {
    bool subgroupSizeControl = false;        // requiredSubgroupSizeStages supported
    uint32_t subgroupSize = 0;               // effective subgroup size (0 = unknown)
    bool subgroupArithmetic = false;         // subgroup arithmetic present
    bool bufferDeviceAddress = false;        // VkPhysicalDeviceFeatures::bufferDeviceAddress
    bool bufferDeviceAddress4Aligned = false;  // >=4-byte min BDA alignment for buffers
    bool integerDotProduct = false;          // shaderIntegerDotProduct feature
    float estimatedRowsPerMs = 0.0f;         // calibration input for slice sizing
};

struct PlannerConfig {
    float targetSliceMs = 5.0f;  // aim below this per-slice cost
    float hardSliceMs = 8.0f;    // never exceed (tile-based dispatch budget)
    uint32_t qBlock = 32;        // Q8_0 block width
};

// One finite dispatch: rowOffset..rowOffset+rowCount-1 of the output plus
// the vkCmdPipelineBarrier arguments the host must issue after this slice
// before any dependent read.
struct SlicePlan {
    uint32_t rowOffset = 0;
    uint32_t rowCount = 0;
    uint32_t cols = 0;
    float estimatedMs = 0.0f;
    Variant variant = Variant::kBaseline;
    uint32_t barrierSrcStage = vkbits::kStageCompute;
    uint32_t barrierDstStage = vkbits::kStageCompute;
    uint32_t barrierSrcAccess = vkbits::kAccessShaderWrite;
    uint32_t barrierDstAccess = vkbits::kAccessShaderRead;
    bool finalSlice = false;  // host also fences to host reads after this one
};

// Decide which shader variant may run on this device. Any missing
// capability falls back to the portable baseline; device init never fails
// because of a missing optimized-path capability.
inline Variant SelectVariant(const DeviceCaps& caps) {
    const bool subgroupOk = caps.subgroupSizeControl && caps.subgroupSize == 128u &&
                            caps.subgroupArithmetic;
    const bool bdaOk = caps.bufferDeviceAddress && caps.bufferDeviceAddress4Aligned;
    if (subgroupOk && bdaOk && caps.integerDotProduct) {
        return Variant::kVolcanic;
    }
    return Variant::kBaseline;
}

// Split `rows` output rows into finite slices each estimated below the
// millisecond budget. Returns an empty list for degenerate shapes
// (rows == 0, cols == 0, or cols not a multiple of the Q8_0 block size —
// the caller must reject those before planning, mirroring the shaders'
// precondition).
inline std::vector<SlicePlan> PlanSlices(uint32_t rows, uint32_t cols,
                                         const DeviceCaps& caps,
                                         const PlannerConfig& cfg) {
    std::vector<SlicePlan> slices;
    if (rows == 0u || cols == 0u || cfg.qBlock == 0u) {
        return slices;
    }
    if ((cols % cfg.qBlock) != 0u) {
        return slices;
    }
    const Variant variant = SelectVariant(caps);
    if (variant == Variant::kVolcanic && caps.subgroupSize != 128u) {
        // Defensive: SelectVariant already guarantees this; keep the guard
        // so a future edit cannot silently emit a mis-sized dispatch.
        return slices;
    }

    float rowsPerMs = caps.estimatedRowsPerMs;
    if (!std::isfinite(rowsPerMs) || rowsPerMs < 1.0f) {
        // Conservative default: one row per 256-wide step at 1.5 GHz-class
        // throughput estimate; hosts with a real calibration override it.
        // Non-finite, non-positive, and sub-row-per-millisecond
        // calibrations (NaN/Inf/denormals) fall back for the same reason:
        // they would otherwise poison the slice math below and an
        // out-of-range float->uint32 cast is undefined behavior. A real
        // device cannot sustain less than one row per millisecond, so
        // nothing legitimate is lost by the floor.
        rowsPerMs = 1024.0f;
    }
    // Wider rows cost proportionally more per row.
    const float widthPenalty = static_cast<float>(cols) / 1024.0f;
    const float effRowsPerMs = rowsPerMs / widthPenalty;
    // Clamp in float space before casting. An out-of-range or non-finite
    // float->uint32 conversion is undefined behavior, and an uncapped
    // rows-per-slice would also emit a single dispatch larger than the
    // Vulkan-guaranteed workgroup limit. cfg.targetSliceMs is validated the
    // same way: a NaN/negative target degrades to one row per slice.
    const float wantRowsPerSlice = effRowsPerMs * cfg.targetSliceMs;
    uint32_t rowsPerSlice = 1u;
    if (wantRowsPerSlice >= 1.0f) {
        if (wantRowsPerSlice >= static_cast<float>(rows)) {
            rowsPerSlice = rows;
        } else {
            rowsPerSlice = static_cast<uint32_t>(wantRowsPerSlice);
        }
    }
    if (rowsPerSlice > kMaxGuaranteedWorkgroups) {
        rowsPerSlice = kMaxGuaranteedWorkgroups;
    }

    for (uint32_t offset = 0u; offset < rows;) {
        SlicePlan slice;
        slice.rowOffset = offset;
        slice.rowCount = std::min(rowsPerSlice, rows - offset);
        slice.cols = cols;
        slice.variant = variant;
        slice.estimatedMs =
            static_cast<float>(slice.rowCount) / effRowsPerMs;
        offset += slice.rowCount;
        if (offset >= rows) {
            slice.finalSlice = true;
            // Final slice additionally orders against host reads.
            slice.barrierDstAccess = vkbits::kAccessShaderRead | vkbits::kAccessHostRead;
        }
        slices.push_back(slice);
    }
    return slices;
}

// VK_ERROR_DEVICE_LOST recovery state machine.
//
//   Ready --onDeviceLost()--> Halted --tearDown()--> Recreating
//   Recreating --resumeOnFallback()--> Resumed (last checkpoint restored)
//   Any state --finish()--> Ready
//
// Checkpoints record the index of the last FULLY completed slice; resume
// replays only slices strictly after it, always on the baseline variant.
// lastCompletedSlice() is only meaningful when hasCheckpoint() is true:
// before any completion it reads 0 by convention and must be ignored (the
// zero-completion resume position is slice 0, not slice 1).
enum class SessionState : uint8_t {
    kReady = 0,
    kHalted = 1,
    kRecreating = 2,
    kResumed = 3,
    kFailed = 4,
};

class DeviceLostSession {
   public:
    DeviceLostSession() = default;

    SessionState state() const { return state_; }
    uint32_t lastCompletedSlice() const { return lastCompletedSlice_; }
    bool hasCheckpoint() const { return hasCheckpoint_; }

    void RecordSliceCompleted(uint32_t sliceIndex) {
        if (state_ != SessionState::kReady && state_ != SessionState::kResumed) {
            return;
        }
        lastCompletedSlice_ = sliceIndex;
        hasCheckpoint_ = true;
    }

    SessionState OnDeviceLost() {
        if (state_ == SessionState::kFailed) {
            return state_;
        }
        state_ = SessionState::kHalted;
        return state_;
    }

    SessionState TearDown() {
        if (state_ != SessionState::kHalted) {
            state_ = SessionState::kFailed;
            return state_;
        }
        state_ = SessionState::kRecreating;
        return state_;
    }

    // Rebuilds the session on the portable baseline path, resuming after
    // the last checkpoint. Returns the state the session lands in.
    SessionState ResumeOnFallback(Variant& outVariant) {
        if (state_ != SessionState::kRecreating) {
            state_ = SessionState::kFailed;
            outVariant = Variant::kBaseline;
            return state_;
        }
        outVariant = Variant::kBaseline;
        state_ = SessionState::kResumed;
        return state_;
    }

    SessionState Finish() {
        if (state_ == SessionState::kResumed || state_ == SessionState::kReady) {
            state_ = SessionState::kReady;
            // A finished session starts fresh: drop the checkpoint so a
            // stale resume position cannot leak into the next job.
            lastCompletedSlice_ = 0u;
            hasCheckpoint_ = false;
            return state_;
        }
        state_ = SessionState::kFailed;
        return state_;
    }

   private:
    SessionState state_ = SessionState::kReady;
    uint32_t lastCompletedSlice_ = 0u;
    bool hasCheckpoint_ = false;
};

}  // namespace freepvr::gemv
