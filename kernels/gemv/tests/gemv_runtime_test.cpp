// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
//
// Host unit tests for the finite-dispatch GEMV runtime (no Vulkan SDK
// needed): capability gating, slice budgeting, barrier descriptors, and
// the VK_ERROR_DEVICE_LOST checkpoint/resume state machine.
// Exit status 0 = all checks passed.

#include <cstdio>
#include <cstdint>
#include <cmath>
#include <limits>

#include "gemv_runtime.hpp"

namespace {

using freepvr::gemv::DeviceCaps;
using freepvr::gemv::DeviceLostSession;
using freepvr::gemv::PlannerConfig;
using freepvr::gemv::SelectVariant;
using freepvr::gemv::SessionState;
using freepvr::gemv::Variant;
using freepvr::gemv::PlanSlices;
using freepvr::gemv::kMaxGuaranteedWorkgroups;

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

// Adversarial hardening: hostile calibrations, degenerate and extreme
// shapes, dispatch-size ceiling, and session edge transitions. Every one of
// these must stay UB-free (pass under ASan+UBSan) and preserve the
// invariants: contiguous full coverage, one-row minimum, finite estimates,
// no dispatch above the Vulkan-guaranteed workgroup floor.
void CheckPlanInvariants(const std::vector<freepvr::gemv::SlicePlan>& slices,
                         uint32_t rows, const char* what) {
    uint32_t covered = 0;
    for (size_t i = 0; i < slices.size(); ++i) {
        const auto& s = slices[i];
        CHECK(s.rowCount >= 1u, what);
        CHECK(s.rowCount <= kMaxGuaranteedWorkgroups, what);
        CHECK(s.rowOffset == covered, "slices must be contiguous from 0");
        CHECK(std::isfinite(s.estimatedMs) && s.estimatedMs >= 0.0f, what);
        covered += s.rowCount;
        CHECK(s.finalSlice == (i + 1 == slices.size()), "final flag only on last slice");
    }
    CHECK(covered == rows, "slices must cover all rows exactly once");
}

void TestAdversarialHostileCalibration() {
    DeviceCaps caps = FullCaps();
    PlannerConfig cfg;
    const float hostile[] = {
        1e30f, -1e30f, 1e9f, 2.0e8f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::denorm_min(),
        1e-30f, -1.0f, 0.0f,
    };
    for (float h : hostile) {
        caps.estimatedRowsPerMs = h;
        auto slices = PlanSlices(1000u, 32u, caps, cfg);
        CHECK(!slices.empty(), "hostile calibration must still plan (fallback or clamp)");
        CheckPlanInvariants(slices, 1000u, "hostile calibration keeps plan invariants");
    }
    // Hostile planner targets degrade to one row per slice, never UB.
    caps.estimatedRowsPerMs = 4096.0f;
    for (float t : {-1.0f, 0.0f, std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity()}) {
        PlannerConfig hostileCfg;
        hostileCfg.targetSliceMs = t;
        auto slices = PlanSlices(64u, 64u, caps, hostileCfg);
        CHECK(!slices.empty(), "hostile target slice budget must still plan");
        CheckPlanInvariants(slices, 64u, "hostile target keeps plan invariants");
    }
    // Huge but in-range calibration must never emit a dispatch above the
    // Vulkan-guaranteed workgroup floor.
    caps.estimatedRowsPerMs = 2.0e8f;
    auto big = PlanSlices(400000000u, 4096u, caps, cfg);
    CHECK(!big.empty(), "huge calibration must plan");
    CheckPlanInvariants(big, 400000000u, "huge calibration respects dispatch ceiling");
}

void TestAdversarialShapes() {
    DeviceCaps caps = FullCaps();
    PlannerConfig cfg;
    // Minimal shape: one row, one Q8_0 block.
    auto one = PlanSlices(1u, 32u, caps, cfg);
    CHECK(one.size() == 1u && one[0].rowCount == 1u && one[0].finalSlice,
          "1x32 plans one final slice of one row");
    // Non-multiple / tiny column counts are caller-rejected (empty plan).
    CHECK(PlanSlices(8u, 1u, caps, cfg).empty(), "cols=1 plans nothing");
    CHECK(PlanSlices(8u, 31u, caps, cfg).empty(), "cols=31 plans nothing");
    CHECK(PlanSlices(8u, 33u, caps, cfg).empty(), "cols=33 plans nothing");
    CHECK(PlanSlices(8u, 63u, caps, cfg).empty(), "cols=63 plans nothing");
    // Full UINT32_MAX row count: offset arithmetic must not wrap.
    auto huge = PlanSlices(0xFFFFFFFFu, 1024u, caps, cfg);
    CHECK(!huge.empty() && huge.back().finalSlice, "UINT32_MAX rows plan to a final slice");
    CheckPlanInvariants(huge, 0xFFFFFFFFu, "UINT32_MAX rows keep coverage invariants");
    // Deterministic pseudo-random sweep over shapes and calibrations.
    uint32_t state = 0xC0FFEEu;
    auto nxt = [&state]() {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    const uint32_t kCols[] = {32u, 64u, 96u, 128u, 256u, 512u, 1024u};
    for (int iter = 0; iter < 300; ++iter) {
        DeviceCaps fuzzCaps = FullCaps();
        fuzzCaps.estimatedRowsPerMs =
            static_cast<float>(nxt() % 1000000000u + 1u) * 0.001f;
        const uint32_t rows = (nxt() % 65536u) + 1u;
        const uint32_t cols = kCols[nxt() % 7u];
        auto slices = PlanSlices(rows, cols, fuzzCaps, cfg);
        CHECK(!slices.empty(), "fuzz shape must plan");
        CheckPlanInvariants(slices, rows, "fuzz plan keeps invariants");
    }
}

void TestAdversarialSession() {
    // Device loss before any completion: no checkpoint, resume-from-0.
    DeviceLostSession fresh;
    CHECK(!fresh.hasCheckpoint(), "fresh session has no checkpoint");
    fresh.OnDeviceLost();
    fresh.TearDown();
    Variant v = Variant::kVolcanic;
    fresh.ResumeOnFallback(v);
    CHECK(!fresh.hasCheckpoint(), "loss with zero completions keeps no checkpoint");

    // Double loss while halted must stay halted, not fail.
    DeviceLostSession dbl;
    dbl.OnDeviceLost();
    CHECK(dbl.OnDeviceLost() == SessionState::kHalted, "double device-lost stays halted");

    // Finish drops the checkpoint so it cannot leak into the next job.
    DeviceLostSession s;
    s.RecordSliceCompleted(7u);
    CHECK(s.hasCheckpoint() && s.lastCompletedSlice() == 7u, "checkpoint recorded");
    s.OnDeviceLost();
    s.TearDown();
    Variant rv = Variant::kVolcanic;
    s.ResumeOnFallback(rv);
    CHECK(s.Finish() == SessionState::kReady, "finish returns to ready");
    CHECK(!s.hasCheckpoint(), "finish must drop the stale checkpoint");
    // Recording ignored outside Ready/Resumed.
    DeviceLostSession g;
    g.OnDeviceLost();
    g.RecordSliceCompleted(3u);
    CHECK(!g.hasCheckpoint(), "record while halted is ignored");
    // Resume from Resumed (no teardown) must fail closed.
    DeviceLostSession r;
    r.RecordSliceCompleted(0u);
    r.OnDeviceLost();
    r.TearDown();
    Variant rv2 = Variant::kVolcanic;
    r.ResumeOnFallback(rv2);
    Variant rv3 = Variant::kVolcanic;
    CHECK(r.ResumeOnFallback(rv3) == SessionState::kFailed, "double resume fails closed");
}

}  // namespace

int main() {
    TestGating();
    TestSlices();
    TestDeviceLost();
    TestAdversarialHostileCalibration();
    TestAdversarialShapes();
    TestAdversarialSession();
    if (g_failures == 0) {
        std::printf("gemv_runtime_test: all checks passed\n");
    } else {
        std::printf("gemv_runtime_test: %d check(s) failed\n", g_failures);
    }
    return g_failures == 0 ? 0 : 1;
}
