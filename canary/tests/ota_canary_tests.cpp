// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
// Host unit tests for the DXT/CXTP OTA canary engine. No Vulkan, no files,
// no network: every check is deterministic on any IEEE-754 host.
//
// Covers: seeded determinism, buffer-slot reuse correctness, fault
// injection and fine-grained quarantine (reuse-only fault disables only the
// buffer_reuse flag; kernel-wide fault disables only that variant), and
// sibling-variant isolation.

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "canary.h"

namespace fc = freepvr::canary;

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(cond)) {                                                             \
      ++g_failures;                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
    }                                                                          \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                  \
  do {                                                                         \
    ++g_checks;                                                                \
    if (std::fabs((a) - (b)) > (tol)) {                                        \
      ++g_failures;                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s ~= %s (%g vs %g)\n", __FILE__,     \
                   __LINE__, #a, #b, (double)(a), (double)(b));                \
    }                                                                          \
  } while (0)

void test_seeded_determinism() {
  fc::SeedGenerator a(42), b(42);
  for (int i = 0; i < 64; ++i) CHECK(a.next_u32() == b.next_u32());
  fc::SeedGenerator c(43);
  fc::SeedGenerator d(42);
  bool differs = false;
  for (int i = 0; i < 16; ++i) {
    if (c.next_u32() != d.next_u32()) differs = true;
  }
  CHECK(differs);
}

void test_clean_pass_bit_exact() {
  fc::RunConfig cfg;
  cfg.seed = 42;
  cfg.vector_count = 128;
  cfg.dispatch_count = 8;
  cfg.fault = fc::FaultMode::kNone;
  for (fc::Variant v : fc::all_variants()) {
    for (fc::BufferReuseMode m :
         {fc::BufferReuseMode::kFreshBuffer, fc::BufferReuseMode::kSlotReuse,
          fc::BufferReuseMode::kSlotReuseStress}) {
      const fc::VariantResult r = fc::run_variant(cfg, v, m);
      CHECK(r.pass);
      CHECK(r.max_abs_error == 0.0);
      CHECK(r.max_rel_error == 0.0);
      CHECK(r.failing_vector_index == -1);
      CHECK(r.dispatches.size() == 8U);
    }
  }
}

void test_repeated_slot_reuse_matches_fresh() {
  fc::RunConfig cfg;
  cfg.seed = 7;
  cfg.vector_count = 128;
  cfg.dispatch_count = 32;
  cfg.fault = fc::FaultMode::kNone;
  for (fc::Variant v : fc::all_variants()) {
    const fc::VariantResult fresh =
        fc::run_variant(cfg, v, fc::BufferReuseMode::kFreshBuffer);
    const fc::VariantResult reuse =
        fc::run_variant(cfg, v, fc::BufferReuseMode::kSlotReuse);
    CHECK(fresh.pass && reuse.pass);
    CHECK(fresh.dispatches.back().output_hash == reuse.dispatches.back().output_hash);
  }
}

void test_quarantine_policy_table() {
  const fc::QuarantineAction none = fc::decide_quarantine(false, false);
  CHECK(!none.disable_variant && !none.disable_buffer_reuse_only);
  const fc::QuarantineAction reuse_only = fc::decide_quarantine(false, true);
  CHECK(reuse_only.disable_buffer_reuse_only && !reuse_only.disable_variant);
  const fc::QuarantineAction always = fc::decide_quarantine(true, true);
  CHECK(always.disable_variant && !always.disable_buffer_reuse_only);
  const fc::QuarantineAction fresh_only = fc::decide_quarantine(true, false);
  CHECK(fresh_only.disable_variant && !fresh_only.disable_buffer_reuse_only);

  fc::VariantPolicy p;
  fc::apply_quarantine(p, reuse_only);
  CHECK(p.enabled && !p.buffer_reuse_allowed);
  fc::VariantPolicy q;
  fc::apply_quarantine(q, always);
  CHECK(!q.enabled && !q.buffer_reuse_allowed);
}

fc::VariantResult run_under(const fc::RunConfig& cfg, fc::Variant v,
                            fc::BufferReuseMode m) {
  return fc::run_variant(cfg, v, m);
}

void test_reuse_only_fault_quarantines_flag_only() {
  fc::RunConfig cfg;
  cfg.seed = 1234;
  cfg.vector_count = 128;
  cfg.dispatch_count = 8;
  cfg.fault = fc::FaultMode::kCorruptOnlyOnReuse;
  cfg.fault_variant = fc::Variant::kGemvF32Fma;

  const fc::VariantResult fresh =
      run_under(cfg, fc::Variant::kGemvF32Fma, fc::BufferReuseMode::kFreshBuffer);
  const fc::VariantResult reuse =
      run_under(cfg, fc::Variant::kGemvF32Fma, fc::BufferReuseMode::kSlotReuse);
  CHECK(fresh.pass);
  CHECK(!reuse.pass);
  CHECK(reuse.failing_vector_index >= 0);
  CHECK(reuse.failing_dispatch_index >= 1);

  const fc::QuarantineAction action =
      fc::decide_quarantine(!fresh.pass, !reuse.pass);
  fc::VariantPolicy policy;
  fc::apply_quarantine(policy, action);
  CHECK(policy.enabled);
  CHECK(!policy.buffer_reuse_allowed);

  // Fresh-buffer evidence still passes bit-exact: the variant keeps running.
  CHECK(fresh.max_abs_error == 0.0);
}

void test_always_fault_quarantines_variant_only() {
  fc::RunConfig cfg;
  cfg.seed = 99;
  cfg.vector_count = 128;
  cfg.dispatch_count = 8;
  cfg.fault = fc::FaultMode::kCorruptAlways;
  cfg.fault_variant = fc::Variant::kSaxpyF32Affine;

  const fc::VariantResult fresh =
      run_under(cfg, fc::Variant::kSaxpyF32Affine, fc::BufferReuseMode::kFreshBuffer);
  const fc::VariantResult reuse =
      run_under(cfg, fc::Variant::kSaxpyF32Affine, fc::BufferReuseMode::kSlotReuse);
  CHECK(!fresh.pass);
  CHECK(!reuse.pass);

  const fc::QuarantineAction action =
      fc::decide_quarantine(!fresh.pass, !reuse.pass);
  fc::VariantPolicy policy;
  fc::apply_quarantine(policy, action);
  CHECK(!policy.enabled);
  CHECK(!policy.buffer_reuse_allowed);
}

void test_sibling_variants_unaffected() {
  fc::RunConfig cfg;
  cfg.seed = 2026;
  cfg.vector_count = 128;
  cfg.dispatch_count = 8;
  cfg.fault = fc::FaultMode::kCorruptAlways;
  cfg.fault_variant = fc::Variant::kGemvF32Fma;

  for (fc::Variant v :
       {fc::Variant::kSaxpyF32Affine, fc::Variant::kIaddXorU32}) {
    const fc::VariantResult r =
        run_under(cfg, v, fc::BufferReuseMode::kSlotReuse);
    CHECK(r.pass);
    CHECK(r.max_abs_error == 0.0);
  }
  const fc::VariantResult victim =
      run_under(cfg, fc::Variant::kGemvF32Fma, fc::BufferReuseMode::kSlotReuse);
  CHECK(!victim.pass);
}

void test_slot_pool_basics() {
  fc::SlotPool pool(2);
  auto& s0 = pool.next_slot(4);
  auto& s1 = pool.next_slot(4);
  auto& s2 = pool.next_slot(4);
  CHECK(&s2 == &s0);
  CHECK(&s1 != &s0);
  pool.barrier();
  pool.barrier();
  CHECK(pool.barrier_count() == 2);
}

void test_json_escape() {
  CHECK(fc::json_escape("a\"b") == "\"a\\\"b\"");
  CHECK(fc::json_escape("x\\y") == "\"x\\\\y\"");
}

void test_tolerance_predicate_fail_closed() {
  const double tol = 1e-5;
  // Combined tolerance: one side within tolerance passes, both over fails.
  CHECK(!fc::error_exceeds_tolerance(0.0, 0.0, tol, tol));
  CHECK(!fc::error_exceeds_tolerance(tol, tol, tol, tol));
  CHECK(!fc::error_exceeds_tolerance(2e-5, 0.0, tol, tol));
  CHECK(fc::error_exceeds_tolerance(2e-5, 2e-5, tol, tol));
  // NaN/Inf scores fail, never pass.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  CHECK(fc::error_exceeds_tolerance(nan, nan, tol, tol));
  CHECK(fc::error_exceeds_tolerance(nan, 0.0, tol, tol));
  CHECK(fc::error_exceeds_tolerance(0.0, nan, tol, tol));
  CHECK(fc::error_exceeds_tolerance(inf, inf, tol, tol));
  // NaN tolerance fails closed too (every dispatch fails safely).
  CHECK(fc::error_exceeds_tolerance(0.0, 0.0, nan, nan));
}

void test_finite_sentinel() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  CHECK(fc::finite_or_sentinel(3.25) == 3.25);
  CHECK(fc::finite_or_sentinel(0.0) == 0.0);
  CHECK(std::isfinite(fc::finite_or_sentinel(nan)));
  CHECK(std::isfinite(fc::finite_or_sentinel(inf)));
  CHECK(fc::finite_or_sentinel(inf) > 0.0);
}

void test_run_variant_invalid_config_fails_closed() {
  fc::RunConfig bad;
  bad.seed = 42;
  bad.vector_count = 128;
  bad.dispatch_count = 4;
  bad.fault = fc::FaultMode::kNone;

  for (int n : {0, -1, -100, fc::kMaxVectors + 1, 2147483647}) {
    fc::RunConfig cfg = bad;
    cfg.vector_count = n;
    const fc::VariantResult r =
        fc::run_variant(cfg, fc::Variant::kGemvF32Fma, fc::BufferReuseMode::kSlotReuse);
    CHECK(!r.pass);
    CHECK(r.failing_vector_index >= 0);
    CHECK(r.max_abs_error > 0.0);
    CHECK(std::isfinite(r.max_abs_error));
    CHECK(std::isfinite(r.max_rel_error));
  }
  for (int d : {0, -1, -9, fc::kMaxDispatches + 1}) {
    fc::RunConfig cfg = bad;
    cfg.dispatch_count = d;
    const fc::VariantResult r =
        fc::run_variant(cfg, fc::Variant::kIaddXorU32, fc::BufferReuseMode::kSlotReuse);
    CHECK(!r.pass);
  }
  // Exact valid boundaries still run and pass: the guard is not over-strict.
  fc::RunConfig min_cfg;
  min_cfg.seed = 0;
  min_cfg.vector_count = 1;
  min_cfg.dispatch_count = 1;
  const fc::VariantResult r =
      fc::run_variant(min_cfg, fc::Variant::kGemvF32Fma, fc::BufferReuseMode::kSlotReuse);
  CHECK(r.pass);
  CHECK(r.dispatches.size() == 1U);
}

void test_slot_pool_clamps_and_stays_safe() {
  fc::SlotPool empty(0);
  auto& a = empty.next_slot(4);
  auto& b = empty.next_slot(4);
  CHECK(&a == &b);  // clamped to a single slot
  CHECK(empty.slot(7).size() == 4U);
  fc::SlotPool negative(-9);
  CHECK(negative.slot(0).empty() || negative.slot(0).size() == 0U);
  // Huge pool sizes clamp instead of allocating unbounded memory.
  fc::RunConfig cfg;
  cfg.seed = 42;
  cfg.vector_count = 8;
  cfg.dispatch_count = 2;
  cfg.slot_pool_size = 2147483647;
  const fc::VariantResult r =
      fc::run_variant(cfg, fc::Variant::kIaddXorU32, fc::BufferReuseMode::kSlotReuse);
  CHECK(r.pass);
}

void test_json_escape_controls() {
  CHECK(fc::json_escape("\x08") == "\"\\u0008\"");
  CHECK(fc::json_escape("\x0c") == "\"\\u000c\"");
  CHECK(fc::json_escape("\x01") == "\"\\u0001\"");
  CHECK(fc::json_escape("\n") == "\"\\n\"");
  CHECK(fc::json_escape("\t") == "\"\\t\"");
}

}  // namespace

int main() {
  test_seeded_determinism();
  test_clean_pass_bit_exact();
  test_repeated_slot_reuse_matches_fresh();
  test_quarantine_policy_table();
  test_reuse_only_fault_quarantines_flag_only();
  test_always_fault_quarantines_variant_only();
  test_sibling_variants_unaffected();
  test_slot_pool_basics();
  test_json_escape();
  test_tolerance_predicate_fail_closed();
  test_finite_sentinel();
  test_run_variant_invalid_config_fails_closed();
  test_slot_pool_clamps_and_stays_safe();
  test_json_escape_controls();

  if (g_failures != 0) {
    std::fprintf(stderr, "ota_canary_tests: %d/%d checks FAILED\n", g_failures, g_checks);
    return 1;
  }
  std::printf("ota_canary_tests: all %d checks passed\n", g_checks);
  return 0;
}
