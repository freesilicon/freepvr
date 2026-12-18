# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""D2 clean-room failure-class catalog (#58-#66) verification tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from freepvr_twin.failure_catalog import FAILURE_CATALOG, run_failure_catalog  # noqa: E402
from freepvr_twin.reward import validate_verdict_schema  # noqa: E402


class TestD2FailureCatalog(unittest.TestCase):
    def test_catalog_covers_pr58_through_pr66_with_required_metadata(self) -> None:
        self.assertEqual([spec.mesa_pr for spec in FAILURE_CATALOG], list(range(58, 67)))
        seen_ids = set()
        for spec in FAILURE_CATALOG:
            self.assertNotIn(spec.id, seen_ids)
            seen_ids.add(spec.id)
            self.assertTrue(spec.title)
            self.assertTrue(spec.hw_ddk_scope)
            self.assertTrue(spec.expected_behavior)
            self.assertTrue(spec.bad_signature)
            self.assertTrue(spec.fixed_signature)
            self.assertTrue(spec.cheapest_oracle)

    def test_all_negative_fixtures_fail_and_fixed_fixtures_pass(self) -> None:
        report = run_failure_catalog()
        self.assertTrue(report["pass"], report)
        self.assertEqual(report["count"], 9)

        for row in report["results"]:
            with self.subTest(pr=row["mesa_pr"], id=row["id"]):
                self.assertTrue(row["pair_ok"], row)
                self.assertIs(row["bad_pass"], False)
                self.assertIs(row["good_pass"], True)
                self.assertTrue(row["bad_codes"], f"{row['id']} bad fixture emitted no diagnostic codes")
                self.assertIsNotNone(row["bad_fault_reason"])
                self.assertEqual(validate_verdict_schema(row["bad_verdict"]), [])
                self.assertEqual(validate_verdict_schema(row["good_verdict"]), [])


if __name__ == "__main__":
    unittest.main()
