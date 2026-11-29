// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
// Clean-room DXT/CXTP OTA correctness and regression canary core.
//
// Host-side deterministic model of the finite-dispatch Volcanic compute
// family (Issue #9 siblings): public seeded vectors are dispatched over a
// simulated barrier-synchronized buffer-slot pool, compared against a CPU
// reference, and diagnosed with per-variant / buffer-reuse quarantine.
//
// This header has zero Vulkan dependency by design: no instance, device,
// extension, or pipeline-binary capability is ever requested here. The
// on-device lane (see canary/README.md and canary/PROOF.md) uses stock
// Vulkan compute on the same vectors; this engine only models verdicts,
// quarantine policy, and the JSON receipt on the host.

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace freepvr::canary {

// ---------------------------------------------------------------------------
// Deterministic seeded vectors.
// ---------------------------------------------------------------------------

// splitmix64 generator. Bit-identical in C++ and Python (canary/src/ota_canary.py).
// All arithmetic wraps modulo 2^64 (unsigned overflow is defined).
class SeedGenerator {
 public:
  explicit SeedGenerator(std::uint64_t seed) : state_(seed) {}

  std::uint32_t next_u32() {
    state_ += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<std::uint32_t>(z & 0xFFFFFFFFUL);
  }

  std::uint64_t state() const { return state_; }

 private:
  std::uint64_t state_;
};

// Float input in [-4, 4) quantized to multiples of 1/256. Every value is
// exactly representable in binary32, and every kernel below multiplies by
// exact binary constants (2, 1.5 = 3/2, 0.25 = 2^-2) so reference and
// dispatch results are bit-exact on any IEEE-754 host without FMA
// contraction concerns. Comparisons still use declared tolerances.
inline float float_input_from_u32(std::uint32_t r) {
  const std::uint32_t u = r & 0x7FFU;  // [0, 2048)
  const float x = (static_cast<float>(static_cast<int>(u) - 1024) / 256.0F);
  return x;  // exactly representable; -4.0 .. 3.99609375
}

inline std::uint32_t u32_input_from_u32(std::uint32_t r) {
  return r ^ (r >> 16);  // full-range deterministic u32 inputs
}

// ---------------------------------------------------------------------------
// Variants (public, clean-room descriptions).
// ---------------------------------------------------------------------------

enum class Variant { kGemvF32Fma, kSaxpyF32Affine, kIaddXorU32 };

inline std::string variant_name(Variant v) {
  switch (v) {
    case Variant::kGemvF32Fma:
      return "gemv_f32_fma";
    case Variant::kSaxpyF32Affine:
      return "saxpy_f32_affine";
    case Variant::kIaddXorU32:
      return "iadd_xor_u32";
  }
  return "unknown";
}

inline std::vector<Variant> all_variants() {
  return {Variant::kGemvF32Fma, Variant::kSaxpyF32Affine, Variant::kIaddXorU32};
}

inline bool is_float_variant(Variant v) {
  return v == Variant::kGemvF32Fma || v == Variant::kSaxpyF32Affine;
}

// CPU reference kernels. Used both as the "dispatch" implementation on the
// host and as the golden reference, except fault injection corrupts only
// the dispatch path (see below).
inline float reference_f32(Variant v, float x) {
  if (v == Variant::kGemvF32Fma) return 2.0F * x + 1.0F;
  return 1.5F * x - 0.25F;  // kSaxpyF32Affine
}

inline std::uint32_t reference_u32(Variant v, std::uint32_t x) {
  (void)v;
  return (x + 0x1234U) ^ 0x5A5A5A5AU;
}

// ---------------------------------------------------------------------------
// Buffer-slot reuse model.
// ---------------------------------------------------------------------------

enum class BufferReuseMode { kFreshBuffer, kSlotReuse, kSlotReuseStress };

inline std::string buffer_reuse_mode_name(BufferReuseMode m) {
  switch (m) {
    case BufferReuseMode::kFreshBuffer:
      return "fresh_buffer";
    case BufferReuseMode::kSlotReuse:
      return "slot_reuse";
    case BufferReuseMode::kSlotReuseStress:
      return "slot_reuse_stress";
  }
  return "unknown";
}

enum class FaultMode {
  kNone,
  kCorruptOnlyOnReuse,   // stale-slot / barrier fault: only slot_reuse dispatches go wrong
  kCorruptAlways,        // kernel regression: every dispatch goes wrong
};

struct RunConfig {
  std::uint64_t seed = 42;
  int vector_count = 128;
  int dispatch_count = 16;
  BufferReuseMode reuse_mode = BufferReuseMode::kSlotReuse;
  double tolerance_abs = 1e-5;
  double tolerance_rel = 1e-5;
  FaultMode fault = FaultMode::kNone;
  Variant fault_variant = Variant::kGemvF32Fma;
  int fault_from_dispatch = 1;  // first dispatch index that is corrupted
  int slot_pool_size = 2;       // round-robin pool when reusing slots
};

struct DispatchResult {
  int dispatch_index = 0;
  double duration_ms = 0.0;
  bool pass = false;
  double max_abs_error = 0.0;
  double max_rel_error = 0.0;
  int failing_vector_index = -1;
  std::uint64_t output_hash = 0;  // FNV-1a over output words
};

struct VariantResult {
  Variant variant = Variant::kGemvF32Fma;
  BufferReuseMode reuse_mode = BufferReuseMode::kSlotReuse;
  bool pass = false;
  double max_abs_error = 0.0;
  double max_rel_error = 0.0;
  int failing_vector_index = -1;
  int failing_dispatch_index = -1;
  double total_ms = 0.0;
  std::vector<double> per_dispatch_ms;
  std::vector<DispatchResult> dispatches;
};

inline std::uint64_t fnv1a_hash(const std::vector<std::uint32_t>& words) {
  std::uint64_t h = 1469598103934665603ULL;
  for (std::uint32_t w : words) {
    for (int b = 0; b < 4; ++b) {
      const auto byte = static_cast<std::uint8_t>((w >> (8 * b)) & 0xFFU);
      h ^= byte;
      h *= 1099511628211ULL;
    }
  }
  return h;
}

// Fail-closed tolerance predicate: true when an error exceeds tolerance.
// Any non-finite error exceeds, and NaN can never pass via a finite other
// side; otherwise !(abs <= tol || rel <= tol). The naive
// (abs > tol && rel > tol) would score a NaN output as pass.
inline bool error_exceeds_tolerance(double abs_err, double rel_err,
                                    double tol_abs, double tol_rel) {
  if (!std::isfinite(abs_err) || !std::isfinite(rel_err)) return true;
  return !(abs_err <= tol_abs || rel_err <= tol_rel);
}

// Finite JSON-safe magnitude for a possibly non-finite error. A NaN/Inf
// output still fails the dispatch; only the recorded metric is clamped so
// receipts stay valid strict JSON.
inline double finite_or_sentinel(double value) {
  return std::isfinite(value) ? value : std::numeric_limits<double>::max();
}

// Fail-closed input bounds (mirror MAX_VECTORS / MAX_DISPATCHES /
// MAX_SLOT_POOL in ota_canary.py). Out-of-range sizes yield a failed
// result instead of a vacuous pass or unbounded allocation.
inline constexpr int kMaxVectors = 1000000;
inline constexpr int kMaxDispatches = 10000;
inline constexpr int kMaxSlotPool = 1024;

// One barrier-synchronized slot pool. Host stand-in for a VkBuffer pool with
// a pipeline barrier between dispatches: stale-slot faults can only be
// observed when slots are reused across dispatches.
class SlotPool {
 public:
  explicit SlotPool(int pool_size) : pool_size_(pool_size), next_(0) {
    if (pool_size_ < 1) pool_size_ = 1;
    slots_.assign(static_cast<std::size_t>(pool_size_), {});
  }

  std::vector<std::uint32_t>& next_slot(std::size_t n) {
    auto& slot = slots_[static_cast<std::size_t>(next_)];
    next_ = (next_ + 1) % pool_size_;
    if (slot.size() != n) slot.assign(n, 0U);
    return slot;
  }

  const std::vector<std::uint32_t>& slot(std::size_t i) const {
    return slots_[i % slots_.size()];
  }

  void barrier() {
    // Barrier-synchronized dispatch boundary: no-op on the host, but the
    // hook marks the exact point where a device barrier would order reuse.
    barrier_count_++;
  }

  int barrier_count() const { return barrier_count_; }

 private:
  int pool_size_;
  int next_;
  int barrier_count_ = 0;
  std::vector<std::vector<std::uint32_t>> slots_;
};

struct Timer {
  std::chrono::steady_clock::time_point start;
  void begin() { start = std::chrono::steady_clock::now(); }
  double elapsed_ms() const {
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
  }
};

// Fail-closed result for an invalid configuration (zero/negative/huge
// sizes): verdict fail, a failing vector/dispatch pair, and huge finite
// metrics, so nothing downstream can mistake it for a pass.
inline VariantResult failed_config_result(Variant variant,
                                          BufferReuseMode reuse_mode,
                                          int dispatches) {
  VariantResult result;
  result.variant = variant;
  result.reuse_mode = reuse_mode;
  result.pass = false;
  result.max_abs_error = std::numeric_limits<double>::max();
  result.max_rel_error = std::numeric_limits<double>::max();
  result.failing_vector_index = 0;
  result.failing_dispatch_index = 0;
  const int nd = std::clamp(dispatches, 1, kMaxDispatches);
  result.per_dispatch_ms.assign(static_cast<std::size_t>(nd), 0.0);
  result.dispatches.resize(static_cast<std::size_t>(nd));
  for (int d = 0; d < nd; ++d) {
    DispatchResult dr;
    dr.dispatch_index = d;
    dr.duration_ms = 0.0;
    dr.pass = false;
    dr.max_abs_error = result.max_abs_error;
    dr.max_rel_error = result.max_rel_error;
    dr.failing_vector_index = 0;
    dr.output_hash = 0;
    result.dispatches[static_cast<std::size_t>(d)] = dr;
  }
  return result;
}

// Run all dispatches for one variant. Fault injection corrupts the dispatch
// path only; the CPU reference stays clean.
inline VariantResult run_variant(const RunConfig& cfg_in, Variant variant,
                                 BufferReuseMode reuse_mode) {
  RunConfig cfg = cfg_in;
  cfg.reuse_mode = reuse_mode;
  if (cfg.vector_count < 1 || cfg.vector_count > kMaxVectors ||
      cfg.dispatch_count < 1 || cfg.dispatch_count > kMaxDispatches) {
    return failed_config_result(variant, reuse_mode, cfg.dispatch_count);
  }
  cfg.slot_pool_size = std::clamp(cfg.slot_pool_size, 1, kMaxSlotPool);
  const auto variant_preamble = cfg.seed ^ (static_cast<std::uint64_t>(variant) * 0x9E3779B97F4A7C15ULL);
  SeedGenerator rng(variant_preamble);

  const int n = cfg.vector_count;
  std::vector<std::uint32_t> inputs;
  inputs.reserve(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) inputs.push_back(rng.next_u32());

  VariantResult result;
  result.variant = variant;
  result.reuse_mode = reuse_mode;

  // Fresh-buffer mode models a new VkBuffer per dispatch (no cross-dispatch
  // reuse); slot modes reuse the same pool slots across dispatches.
  SlotPool pool(cfg.slot_pool_size);
  std::vector<std::uint32_t> fresh;
  fresh.assign(static_cast<std::size_t>(n), 0U);

  result.per_dispatch_ms.reserve(static_cast<std::size_t>(cfg.dispatch_count));
  result.dispatches.reserve(static_cast<std::size_t>(cfg.dispatch_count));

  for (int d = 0; d < cfg.dispatch_count; ++d) {
    Timer timer;
    timer.begin();

    std::vector<std::uint32_t>& slot =
        (reuse_mode == BufferReuseMode::kFreshBuffer) ? fresh : pool.next_slot(static_cast<std::size_t>(n));

    // Dispatch kernel (corruption applies here, never to the reference).
    const bool inject_here =
        cfg.fault != FaultMode::kNone && variant == cfg.fault_variant &&
        d >= cfg.fault_from_dispatch &&
        (cfg.fault == FaultMode::kCorruptAlways ||
         reuse_mode != BufferReuseMode::kFreshBuffer);

    for (int i = 0; i < n; ++i) {
      const std::uint32_t in = inputs[static_cast<std::size_t>(i)];
      std::uint32_t out = 0;
      if (is_float_variant(variant)) {
        const float x = float_input_from_u32(in);
        float y = reference_f32(variant, x);
        if (inject_here) {
          // Stale-slot corruption: previous dispatch's leftover bit pattern.
          const std::uint32_t stale = 0x3F800000U ^ static_cast<std::uint32_t>(i);
          float stale_f = 0.0F;
          std::memcpy(&stale_f, &stale, sizeof(stale_f));
          y = stale_f;
        }
        std::memcpy(&out, &y, sizeof(out));
      } else {
        std::uint32_t y = reference_u32(variant, in);
        if (inject_here) y = y ^ 0xA5A5A5A5U ^ static_cast<std::uint32_t>(i);
        out = y;
      }
      slot[static_cast<std::size_t>(i)] = out;
    }
    pool.barrier();

    // Compare against the deterministic CPU reference.
    DispatchResult dr;
    dr.dispatch_index = d;
    dr.max_abs_error = 0.0;
    dr.max_rel_error = 0.0;
    dr.failing_vector_index = -1;
    dr.pass = true;
    for (int i = 0; i < n; ++i) {
      const std::uint32_t in = inputs[static_cast<std::size_t>(i)];
      const std::uint32_t got = slot[static_cast<std::size_t>(i)];
      if (is_float_variant(variant)) {
        const float x = float_input_from_u32(in);
        const float expected = reference_f32(variant, x);
        float got_f = 0.0F;
        std::memcpy(&got_f, &got, sizeof(got));
        const double abs_err = std::fabs(static_cast<double>(got_f) - static_cast<double>(expected));
        const double denom = std::max(1e-12, std::fabs(static_cast<double>(expected)));
        const double rel_err = abs_err / denom;
        // NaN/Inf errors fail the dispatch (see error_exceeds_tolerance);
        // metrics are clamped to finite sentinels for valid JSON.
        if (finite_or_sentinel(abs_err) > dr.max_abs_error) dr.max_abs_error = finite_or_sentinel(abs_err);
        if (finite_or_sentinel(rel_err) > dr.max_rel_error) dr.max_rel_error = finite_or_sentinel(rel_err);
        if (error_exceeds_tolerance(abs_err, rel_err, cfg.tolerance_abs, cfg.tolerance_rel) &&
            dr.failing_vector_index < 0) {
          dr.failing_vector_index = i;
        }
      } else {
        const std::uint32_t expected = reference_u32(variant, in);
        const std::uint32_t diff = got ^ expected;
        if (diff != 0) {
          const double abs_err = static_cast<double>(diff);
          if (abs_err > dr.max_abs_error) dr.max_abs_error = abs_err;
          if (dr.failing_vector_index < 0) dr.failing_vector_index = i;
        }
      }
    }
    dr.pass = (dr.failing_vector_index < 0);
    dr.output_hash = fnv1a_hash(slot);
    dr.duration_ms = timer.elapsed_ms();
    result.per_dispatch_ms.push_back(dr.duration_ms);
    result.dispatches.push_back(dr);
    result.total_ms += dr.duration_ms;
    if (!dr.pass) {
      result.pass = false;
      if (dr.max_abs_error > result.max_abs_error) result.max_abs_error = dr.max_abs_error;
      if (dr.max_rel_error > result.max_rel_error) result.max_rel_error = dr.max_rel_error;
      if (result.failing_vector_index < 0 && dr.failing_vector_index >= 0) {
        result.failing_vector_index = dr.failing_vector_index;
        result.failing_dispatch_index = d;
      }
    }
  }
  if (result.failing_vector_index < 0) result.pass = true;
  return result;
}

// ---------------------------------------------------------------------------
// Fine-grained quarantine policy.
// ---------------------------------------------------------------------------

struct VariantPolicy {
  bool enabled = true;
  bool buffer_reuse_allowed = true;
};

struct QuarantineAction {
  bool disable_variant = false;
  bool disable_buffer_reuse_only = false;
};

inline QuarantineAction decide_quarantine(bool failed_fresh_buffer,
                                          bool failed_slot_reuse) {
  QuarantineAction action;
  if (!failed_fresh_buffer && !failed_slot_reuse) return action;
  if (failed_fresh_buffer) {
    // Reproduces without slot reuse: the kernel itself regressed.
    action.disable_variant = true;
    return action;
  }
  // Only slot_reuse failed: the reuse pattern is at fault, keep the variant
  // enabled on fresh buffers only.
  action.disable_buffer_reuse_only = true;
  return action;
}

inline void apply_quarantine(VariantPolicy& policy, const QuarantineAction& action) {
  if (action.disable_variant) {
    policy.enabled = false;
    policy.buffer_reuse_allowed = false;
  } else if (action.disable_buffer_reuse_only) {
    policy.buffer_reuse_allowed = false;
  }
}

// Minimal JSON string escaping for the receipt writer (no dependencies).
inline std::string json_escape(const std::string& s) {
  std::string out;
  out += '"';
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          const char* hex = "0123456789abcdef";
          out += "\\u00";
          out += hex[(static_cast<unsigned char>(c) >> 4) & 0xF];
          out += hex[static_cast<unsigned char>(c) & 0xF];
        } else {
          out += c;
        }
        break;
    }
  }
  out += '"';
  return out;
}

}  // namespace freepvr::canary
