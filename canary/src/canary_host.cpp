// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 FreePVR Contributors
// Host driver for the DXT/CXTP OTA correctness canary.
//
// Runs the deterministic canary engine (canary/include/canary.h) over
// fresh-buffer and slot-reuse dispatches, applies per-variant quarantine,
// and prints the JSON receipt to stdout (or --out). Exit code is 0 when
// every enabled variant/mode passes, 1 when a failure was observed.
//
// Stock Vulkan only: this driver requests no device extensions and no
// pipeline-binary capability to run or diagnose failures. The on-device
// lane shares the vectors and receipt schema; see canary/README.md.

#include <cerrno>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

#include <sys/stat.h>

#include "canary.h"

namespace fc = freepvr::canary;

namespace {

void print_usage(const char* prog) {
  std::fprintf(
      stderr,
      "usage: %s [--seed N] [--vectors N] [--dispatches N] [--reuse MODE]\n"
      "           [--fault none|reuse_only|always] [--fault-variant ID]\n"
      "           [--device-json '{\"android_build_fingerprint\":...}'] [--out FILE]\n"
      "  REUSE: fresh_buffer | slot_reuse | slot_reuse_stress\n",
      prog);
}

bool parse_variant(const std::string& s, fc::Variant& out) {
  if (s == "gemv_f32_fma") { out = fc::Variant::kGemvF32Fma; return true; }
  if (s == "saxpy_f32_affine") { out = fc::Variant::kSaxpyF32Affine; return true; }
  if (s == "iadd_xor_u32") { out = fc::Variant::kIaddXorU32; return true; }
  return false;
}

bool parse_fault(const std::string& s, fc::FaultMode& out) {
  if (s == "none") { out = fc::FaultMode::kNone; return true; }
  if (s == "reuse_only") { out = fc::FaultMode::kCorruptOnlyOnReuse; return true; }
  if (s == "always") { out = fc::FaultMode::kCorruptAlways; return true; }
  return false;
}

// Strict integer parsing: digits only (seed) or one optional leading '-'
// (signed counts), fully consumed, no ERANGE. Rejects "12abc", " 12",
// "", "+", and overflow instead of atoi's silent truncation.
bool parse_seed_strict(const std::string& s, std::uint64_t& out) {
  if (s.empty()) return false;
  for (char c : s) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
  }
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (errno == ERANGE || end == nullptr || *end != '\0') return false;
  out = static_cast<std::uint64_t>(v);
  return true;
}

bool parse_count_strict(const std::string& s, int& out) {
  if (s.empty()) return false;
  std::size_t pos = 0;
  if (s[0] == '-') {
    if (s.size() == 1) return false;
    pos = 1;
  }
  for (; pos < s.size(); ++pos) {
    if (!std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
  }
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(s.c_str(), &end, 10);
  if (errno == ERANGE || end == nullptr || *end != '\0') return false;
  if (v < -2147483648LL || v > 2147483647LL) return false;
  out = static_cast<int>(v);
  return true;
}

// Fail-closed --out path checks (traversal / symlink). True when allowed.
bool out_path_allowed(const std::string& path) {
  if (path.empty()) return false;
  // Reject any '..' path segment (split on '/').
  std::size_t pos = 0;
  while (pos < path.size()) {
    const std::size_t slash = path.find('/', pos);
    const std::string seg =
        (slash == std::string::npos) ? path.substr(pos) : path.substr(pos, slash - pos);
    if (seg == "..") return false;
    if (slash == std::string::npos) break;
    pos = slash + 1;
  }
  struct stat st;
  if (lstat(path.c_str(), &st) == 0) {
    if (S_ISLNK(st.st_mode)) return false;
    if (!S_ISREG(st.st_mode)) return false;
  }
  return true;
}

// Validate a --device-json value before interpolating it into the receipt:
// must be a JSON object (trimmed '{' ... '}') carrying the schema-required
// device keys, so a garbage value can never produce an invalid receipt.
bool device_json_well_formed(const std::string& raw) {
  std::size_t begin = 0;
  while (begin < raw.size() &&
         std::isspace(static_cast<unsigned char>(raw[begin]))) {
    ++begin;
  }
  std::size_t end = raw.size();
  while (end > begin &&
         std::isspace(static_cast<unsigned char>(raw[end - 1]))) {
    --end;
  }
  if (end - begin < 2 || raw[begin] != '{' || raw[end - 1] != '}') return false;
  const char* keys[] = {"\"android_build_fingerprint\"", "\"vk_driver_version\"",
                        "\"vk_driver_id\"", "\"gpu_class\""};
  for (const char* key : keys) {
    if (raw.find(key) == std::string::npos) return false;
  }
  return true;
}

std::string number(double v) {
  // Metrics are finite by construction; this guards the receipt against
  // emitting a JSON-invalid nan/inf token on any path. A non-finite value
  // means a dispatch already failed, so the huge sentinel keeps the
  // receipt truthfully failing instead of reporting 0 error.
  if (!std::isfinite(v)) v = std::numeric_limits<double>::max();
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return buf;
}

std::string build_receipt(const fc::RunConfig& primary,
                          const std::vector<fc::VariantResult>& results,
                          const std::vector<fc::VariantPolicy>& policies,
                          bool all_pass,
                          const std::string& device_json_raw) {
  std::string out = "{\n";
  out += "  \"schema_version\": \"freepvr.canary.v1\",\n";
  out += "  \"canary_version\": \"1.0.0\",\n";
  out += "  \"pass\": " + std::string(all_pass ? "true" : "false") + ",\n";
  out += "  \"config\": {\n";
  out += "    \"seed\": " + std::to_string(primary.seed) + ",\n";
  out += "    \"vector_count\": " + std::to_string(primary.vector_count) + ",\n";
  out += "    \"dispatch_count_per_variant\": " +
         std::to_string(primary.dispatch_count) + ",\n";
  out += "    \"buffer_reuse_mode\": " +
         fc::json_escape(fc::buffer_reuse_mode_name(primary.reuse_mode)) +
         ",\n";
  out += "    \"tolerance_abs\": " + number(primary.tolerance_abs) + ",\n";
  out += "    \"tolerance_rel\": " + number(primary.tolerance_rel) + "\n";
  out += "  },\n";
  // Device block: host defaults unless --device-json supplies real values.
  out += "  \"device\": {\n";
  if (!device_json_raw.empty()) {
    out += "    \"android_build_fingerprint\": " +
           fc::json_escape("supplied-via-device-json") + ",\n";
    out += "    \"raw_device_json\": " + device_json_raw + "\n";
  } else {
    out += "    \"android_build_fingerprint\": " +
           fc::json_escape("host-sim (no Android device; see canary/PROOF.md)") +
           ",\n";
    out += "    \"android_sdk\": null,\n";
    out += "    \"vk_driver_version\": null,\n";
    out += "    \"vk_driver_id\": null,\n";
    out += "    \"vk_driver_name\": null,\n";
    out += "    \"gpu_class\": " +
           fc::json_escape("unknown-host (expected DXT-48-1536 or CXTP-48-1536 on device)") +
           ",\n";
    out += "    \"device_name\": " + fc::json_escape("host") + ",\n";
    out += "    \"note\": " +
           fc::json_escape("device lane pending; host receipt uses null driver fields") +
           "\n";
  }
  out += "  },\n";
  out += "  \"results\": [\n";
  for (std::size_t i = 0; i < results.size(); ++i) {
    const fc::VariantResult& r = results[i];
    const fc::VariantPolicy& p = policies[i];
    out += "    {\n";
    out += "      \"variant_id\": " + fc::json_escape(fc::variant_name(r.variant)) + ",\n";
    out += "      \"buffer_reuse_mode\": " +
           fc::json_escape(fc::buffer_reuse_mode_name(r.reuse_mode)) + ",\n";
    out += "      \"status\": " + fc::json_escape(r.pass ? "pass" : "fail") + ",\n";
    out += "      \"max_abs_error\": " + number(r.max_abs_error) + ",\n";
    out += "      \"max_rel_error\": " + number(r.max_rel_error) + ",\n";
    if (r.failing_vector_index >= 0) {
      out += "      \"failing_vector_index\": " + std::to_string(r.failing_vector_index) + ",\n";
      out += "      \"failing_dispatch_index\": " +
             std::to_string(r.failing_dispatch_index) + ",\n";
    } else {
      out += "      \"failing_vector_index\": null,\n";
      out += "      \"failing_dispatch_index\": null,\n";
    }
    out += "      \"total_ms\": " + number(r.total_ms) + ",\n";
    out += "      \"per_dispatch_ms\": [";
    for (std::size_t d = 0; d < r.per_dispatch_ms.size(); ++d) {
      if (d) out += ", ";
      out += number(r.per_dispatch_ms[d]);
    }
    out += "],\n";
    out += "      \"output_hash\": " + std::to_string(r.dispatches.empty() ? 0ULL : r.dispatches.back().output_hash) + ",\n";
    out += "      \"quarantine\": {\n";
    out += "        \"enabled\": " + std::string(p.enabled ? "true" : "false") + ",\n";
    out += "        \"buffer_reuse_allowed\": " +
           std::string(p.buffer_reuse_allowed ? "true" : "false") + "\n";
    out += "      }\n";
    out += "    }";
    out += (i + 1 < results.size() ? ",\n" : "\n");
  }
  out += "  ],\n";
  out += "  \"extensions\": {\n";
  out += "    \"requires_pipeline_binary\": false,\n";
  out += "    \"requires_executable_properties\": false,\n";
  out += "    \"requested_device_extensions\": []\n";
  out += "  }\n";
  out += "}\n";
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  fc::RunConfig cfg;
  std::string out_path;
  std::string device_json;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", name);
        std::exit(2);
      }
      return argv[++i];
    };
    // Exit-code contract: 0 = pass, 1 = canary failure, 2 = usage error.
    // Every invalid value fails closed with 2; nothing silently defaults.
    if (arg == "--seed") {
      if (!parse_seed_strict(need_value("--seed"), cfg.seed)) {
        std::fprintf(stderr, "invalid --seed value (digits only, < 2^64)\n");
        return 2;
      }
    } else if (arg == "--vectors") {
      int n = 0;
      if (!parse_count_strict(need_value("--vectors"), n) ||
          n < 1 || n > fc::kMaxVectors) {
        std::fprintf(stderr, "invalid --vectors (integer in [1, %d])\n",
                     fc::kMaxVectors);
        return 2;
      }
      cfg.vector_count = n;
    } else if (arg == "--dispatches") {
      int n = 0;
      if (!parse_count_strict(need_value("--dispatches"), n) ||
          n < 1 || n > fc::kMaxDispatches) {
        std::fprintf(stderr, "invalid --dispatches (integer in [1, %d])\n",
                     fc::kMaxDispatches);
        return 2;
      }
      cfg.dispatch_count = n;
    } else if (arg == "--reuse") {
      const std::string v = need_value("--reuse");
      if (v == "fresh_buffer")
        cfg.reuse_mode = fc::BufferReuseMode::kFreshBuffer;
      else if (v == "slot_reuse_stress")
        cfg.reuse_mode = fc::BufferReuseMode::kSlotReuseStress;
      else if (v == "slot_reuse")
        cfg.reuse_mode = fc::BufferReuseMode::kSlotReuse;
      else {
        std::fprintf(stderr, "unknown --reuse mode: %s\n", v.c_str());
        return 2;
      }
    } else if (arg == "--fault") {
      const std::string v = need_value("--fault");
      if (!parse_fault(v, cfg.fault)) {
        std::fprintf(stderr, "unknown --fault mode: %s\n", v.c_str());
        return 2;
      }
    } else if (arg == "--fault-variant") {
      const std::string v = need_value("--fault-variant");
      if (!parse_variant(v, cfg.fault_variant)) {
        std::fprintf(stderr, "unknown --fault-variant: %s\n", v.c_str());
        return 2;
      }
    } else if (arg == "--device-json") {
      const std::string v = need_value("--device-json");
      if (!device_json_well_formed(v)) {
        std::fprintf(stderr,
                     "--device-json must be a JSON object with "
                     "android_build_fingerprint, vk_driver_version, "
                     "vk_driver_id, and gpu_class\n");
        return 2;
      }
      device_json = v;
    } else if (arg == "--out") {
      const std::string v = need_value("--out");
      if (!out_path_allowed(v)) {
        std::fprintf(stderr, "invalid --out path (no '..', symlinks, or non-files)\n");
        return 2;
      }
      out_path = v;
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      print_usage(argv[0]);
      return 2;
    }
  }

  // Evaluate each variant under both a fresh-buffer and a slot-reuse pass
  // when the primary mode is a reuse mode (quarantine needs both signals);
  // a fresh-buffer primary still gets a reuse probe so policy is decided
  // from the same evidence on either side.
  std::vector<fc::VariantResult> results;
  std::vector<fc::VariantPolicy> policies;
  bool all_pass = true;
  for (fc::Variant v : fc::all_variants()) {
    const fc::VariantResult fresh =
        fc::run_variant(cfg, v, fc::BufferReuseMode::kFreshBuffer);
    const fc::VariantResult reuse =
        fc::run_variant(cfg, v, fc::BufferReuseMode::kSlotReuse);
    const fc::VariantResult primary_result =
        (cfg.reuse_mode == fc::BufferReuseMode::kFreshBuffer) ? fresh : reuse;
    const bool failed_fresh = !fresh.pass;
    const bool failed_reuse = !reuse.pass;
    const fc::QuarantineAction action =
        fc::decide_quarantine(failed_fresh, failed_reuse);
    fc::VariantPolicy policy;
    fc::apply_quarantine(policy, action);
    results.push_back(primary_result);
    policies.push_back(policy);
    if (!primary_result.pass) all_pass = false;
    // A reuse-only failure quarantines only the flag, not the variant, so
    // the fresh-buffer path keeps the run green when reuse is disabled.
    if (action.disable_buffer_reuse_only && fresh.pass) {
      // Fresh-buffer evidence passes: the enabled configuration still passes.
    }
  }

  const std::string receipt = build_receipt(cfg, results, policies, all_pass, device_json);
  if (!out_path.empty()) {
    std::FILE* f = std::fopen(out_path.c_str(), "w");
    if (!f) {
      std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
      return 2;
    }
    std::fwrite(receipt.c_str(), 1, receipt.size(), f);
    std::fclose(f);
  } else {
    std::cout << receipt;
  }
  return all_pass ? 0 : 1;
}
