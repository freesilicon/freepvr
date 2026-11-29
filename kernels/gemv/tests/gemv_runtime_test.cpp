// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
//
// Host unit tests for the finite-dispatch GEMV runtime (no Vulkan SDK
// needed): capability gating, slice budgeting, barrier descriptors, and
// the VK_ERROR_DEVICE_LOST checkpoint/resume state machine.
// Exit status 0 = all checks passed.

#include <cstdio>
#include <cstdint>

#include "gemv_runtime.hpp"

namespace {

using freepvr::gemv::DeviceCaps;
using freepvr::gemv::DeviceLostSession;
using freepvr::gemv::PlannerConfig;
using freepvr::gemv::SelectVariant;
using freepvr::gemv::SessionState;
using freepvr::gemv::Variant;
using freepvr::gemv::PlanSlices;

int g_failures = 0;

#define CHECK(cond, msg)                                        \
    do {                                                        \
        if (!(cond)) {                                          \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
            ++g_failures;                                       \
        }                                                       \
    } while (0)

DeviceCaps FullCaps() {
    DeviceCaps caps;
    caps.subgroupSizeControl = true;
    caps.subgroupSize = 128u;
    caps.subgroupArithmetic = true;
    caps.bufferDeviceAddress = true;
    caps.bufferDeviceAddress4Aligned = true;
    caps.integerDotProduct = true;
    caps.estimatedRowsPerMs = 4096.0f;
    return caps;
}

void TestGating() {
    CHECK(SelectVariant(FullCaps()) == Variant::kVolcanic,
          "full caps must select volcanic variant");
    DeviceCaps noSubgroup = FullCaps();
    noSubgroup.subgroupSize = 32;
    CHECK(SelectVariant(noSubgroup) == Variant::kBaseline,
          "missing subgroup-size control must fall back");
    DeviceCaps noSizeControl = FullCaps();
    noSizeControl.subgroupSizeControl = false;
    CHECK(SelectVariant(noSizeControl) == Variant::kBaseline,
          "no size-control stage must fall back");
    DeviceCaps noBda = FullCaps();
    noBda.bufferDeviceAddress = false;
    CHECK(SelectVariant(noBda) == Variant::kBaseline, "no BDA must fall back");
    DeviceCaps unaligned = FullCaps();
    unaligned.bufferDeviceAddress4Aligned = false;
    CHECK(SelectVariant(unaligned) == Variant::kBaseline,
          "unaligned BDA must fall back");
    DeviceCaps noDot = FullCaps();
    noDot.integerDotProduct = false;
    CHECK(SelectVariant(noDot) == Variant::kBaseline, "no integer dot must fall back");
    DeviceCaps empty;
    CHECK(SelectVariant(empty) == Variant::kBaseline,
          "unknown caps must fall back, never fail init");
}

void TestSlices() {
    DeviceCaps caps = FullCaps();
    PlannerConfig cfg;
    // 65536 rows at 4096 rows/ms (cols=1024, no width penalty) is ~16ms of
    // work, so it must split into multiple slices (~16384 rows each).
    auto slices = PlanSlices(65536, 1024, caps, cfg);
    CHECK(slices.size() >= 2, "plan must split into multiple finite slices");
    uint32_t covered = 0;
    for (const auto& s : slices) {
        CHECK(s.estimatedMs < cfg.hardSliceMs, "every slice under 8ms budget");
        CHECK(s.variant == Variant::kVolcanic, "planned variant follows gating");
        CHECK(s.barrierSrcStage != 0u && s.barrierDstStage != 0u,
              "every slice carries a pipeline barrier");
        covered += s.rowCount;
    }
    CHECK(covered == 65536u, "slices must cover all rows exactly once");
    CHECK(slices.back().finalSlice, "last slice must be marked final");
    CHECK(!slices.front().finalSlice, "non-final slice must not be final");

    auto baseline = PlanSlices(64, 32, DeviceCaps{}, cfg);
    CHECK(!baseline.empty() && baseline[0].variant == Variant::kBaseline,
          "fallback caps plan on baseline variant");

    CHECK(PlanSlices(0, 32, caps, cfg).empty(), "zero rows plans nothing");
    CHECK(PlanSlices(8, 0, caps, cfg).empty(), "zero cols plans nothing");
    CHECK(PlanSlices(8, 30, caps, cfg).empty(),
          "cols not multiple of block plans nothing (caller must reject)");
}

void TestDeviceLost() {
    DeviceLostSession session;
    CHECK(session.state() == SessionState::kReady, "session starts ready");
    session.RecordSliceCompleted(0u);
    session.RecordSliceCompleted(1u);
    CHECK(session.hasCheckpoint() && session.lastCompletedSlice() == 1u,
          "checkpoint records last completed slice");

    CHECK(session.OnDeviceLost() == SessionState::kHalted, "lost halts");
    CHECK(session.TearDown() == SessionState::kRecreating, "teardown recreates");
    Variant resumed = Variant::kVolcanic;
    CHECK(session.ResumeOnFallback(resumed) == SessionState::kResumed,
          "resume lands in resumed state");
    CHECK(resumed == Variant::kBaseline, "resume always uses baseline path");
    // Resume position: slices 0..1 done, first replayed slice is index 2.
    uint32_t nextSlice = session.lastCompletedSlice() + 1u;
    CHECK(nextSlice == 2u, "resume continues after last checkpoint");
    CHECK(session.Finish() == SessionState::kReady, "finish returns to ready");

    DeviceLostSession bad;
    CHECK(bad.TearDown() == SessionState::kFailed,
          "teardown without halt must fail closed");
    DeviceLostSession bad2;
    bad2.OnDeviceLost();
    Variant v = Variant::kVolcanic;
    CHECK(bad2.ResumeOnFallback(v) == SessionState::kFailed,
          "resume without teardown must fail closed");
}

}  // namespace

int main() {
    TestGating();
    TestSlices();
    TestDeviceLost();
    if (g_failures == 0) {
        std::printf("gemv_runtime_test: all checks passed\n");
    } else {
        std::printf("gemv_runtime_test: %d check(s) failed\n", g_failures);
    }
    return g_failures == 0 ? 0 : 1;
}
