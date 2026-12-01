#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""Unit tests for the anti-mock Vulkan probe/canary and C++ SPDX audit guards."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_SCRIPT = REPO_ROOT / "scripts" / "clean-room-audit.sh"


class TestCleanRoomAntiMockAudit(unittest.TestCase):
    def _run_audit_in_temp_tree(self, files: dict[str, str]) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory(prefix="freepvr_audit_") as td:
            root = Path(td)
            script_dst = root / "scripts" / "clean-room-audit.sh"
            script_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(AUDIT_SCRIPT, script_dst)

            for rel, content in files.items():
                dst = root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")

            return subprocess.run(
                ["bash", str(script_dst)],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )

    def test_cpu_only_fake_canary_fails_audit(self) -> None:
        proc = self._run_audit_in_temp_tree(
            {
                "canary/fake_canary.cpp": """
                    // SPDX-License-Identifier: Apache-2.0
                    #include <cstdio>
                    int main() {
                        // Pretends to run vkCreateInstance on GPU, actually CPU-only.
                        std::puts("synthetic cpu result");
                        return 0;
                    }
                """,
            }
        )
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("[ANTI-MOCK]", proc.stderr)
        self.assertIn("canary/fake_canary.cpp", proc.stderr)

    def test_cpu_only_fake_probe_fails_audit(self) -> None:
        proc = self._run_audit_in_temp_tree(
            {
                "probes/fake_probe.cc": """
                    // SPDX-License-Identifier: Apache-2.0
                    int main() { return 0; }
                """,
            }
        )
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("[ANTI-MOCK]", proc.stderr)
        self.assertIn("probes/fake_probe.cc", proc.stderr)

    def test_real_vulkan_canary_passes_audit(self) -> None:
        proc = self._run_audit_in_temp_tree(
            {
                "canary/real_canary.c": """
                    // SPDX-License-Identifier: Apache-2.0
                    #include <vulkan/vulkan.h>
                    int run_canary(VkInstanceCreateInfo *ci, VkQueue queue, VkSubmitInfo *si) {
                        VkInstance inst = VK_NULL_HANDLE;
                        if (vkCreateInstance(ci, NULL, &inst) != VK_SUCCESS) return 1;
                        return vkQueueSubmit(queue, 1, si, VK_NULL_HANDLE) == VK_SUCCESS ? 0 : 1;
                    }
                """,
            }
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_explicit_unit_tests_and_headers_allowed(self) -> None:
        proc = self._run_audit_in_temp_tree(
            {
                "canary/helper_test.cpp": """
                    // SPDX-License-Identifier: Apache-2.0
                    int main() { return 0; }
                """,
                "probes/test_helper.cc": """
                    // SPDX-License-Identifier: Apache-2.0
                    int main() { return 0; }
                """,
                "canary/tests/harness.cpp": """
                    // SPDX-License-Identifier: Apache-2.0
                    int main() { return 0; }
                """,
                "canary/common.hpp": """
                    // SPDX-License-Identifier: Apache-2.0
                    #pragma once
                    struct CanaryConfig { int iterations; };
                """,
            }
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_cpp_extensions_require_spdx_header(self) -> None:
        for rel in ("canary/helper_test.cpp", "probes/test_helper.cc", "canary/common.hpp"):
            with self.subTest(path=rel):
                proc = self._run_audit_in_temp_tree({rel: "int ok = 1;\n"})
                self.assertNotEqual(proc.returncode, 0, proc.stdout)
                self.assertIn("[SPDX]", proc.stderr)
                self.assertIn(rel, proc.stderr)


if __name__ == "__main__":
    unittest.main()
