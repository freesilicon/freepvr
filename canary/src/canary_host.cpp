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

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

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

fc::Variant parse_variant(const std::string& s) {
  if (s == "gemv_f32_fma") return fc::Variant::kGemvF32Fma;
  if (s == "saxpy_f32_affine") return fc::Variant::kSaxpyF32Affine;
  if (s == "iadd_xor_u32") return fc::Variant::kIaddXorU32;
  return fc::Variant::kGemvF32Fma;
}

fc::FaultMode parse_fault(const std::string& s) {
  if (s == "reuse_only") return fc::FaultMode::kCorruptOnlyOnReuse;
  if (s == "always") return fc::FaultMode::kCorruptAlways;
  return fc::FaultMode::kNone;
}

std::string number(double v) {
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
    if (arg == "--seed")
      cfg.seed = std::strtoull(need_value("--seed").c_str(), nullptr, 10);
    else if (arg == "--vectors")
      cfg.vector_count = std::atoi(need_value("--vectors").c_str());
    else if (arg == "--dispatches")
      cfg.dispatch_count = std::atoi(need_value("--dispatches").c_str());
    else if (arg == "--reuse") {
      const std::string v = need_value("--reuse");
      if (v == "fresh_buffer")
        cfg.reuse_mode = fc::BufferReuseMode::kFreshBuffer;
      else if (v == "slot_reuse_stress")
        cfg.reuse_mode = fc::BufferReuseMode::kSlotReuseStress;
      else
        cfg.reuse_mode = fc::BufferReuseMode::kSlotReuse;
    } else if (arg == "--fault")
      cfg.fault = parse_fault(need_value("--fault"));
    else if (arg == "--fault-variant")
      cfg.fault_variant = parse_variant(need_value("--fault-variant"));
    else if (arg == "--device-json")
      device_json = need_value("--device-json");
    else if (arg == "--out")
      out_path = need_value("--out");
    else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      print_usage(argv[0]);
      return 2;
    }
  }
  if (cfg.vector_count <= 0) cfg.vector_count = 128;
  if (cfg.dispatch_count <= 0) cfg.dispatch_count = 16;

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
