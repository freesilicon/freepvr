# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FreePVR Contributors
"""
Offline regression tests for `validate_cdm_stream` (Volcanic CDM compute dispatch).

`validate_bundle` only reaches a handful of CDM paths. These tests drive the validator
directly to pin the diagnostics for STREAM_LINK framing, indirect dispatch, reserved
KERNEL bitfields, and dealloc-fence terminate / STREAM_RETURN handling.

  python3 -m unittest tests.test_cdm_compute_stream -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

_PKG_ROOT = str(Path(__file__).resolve().parent.parent)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from freepvr_twin.freecs import validate_cdm_stream  # noqa: E402

# Direct 128-lane compute kernel: block_type=0, wg_mode=1, usc_unified_size=160, 128x1x1.
DIRECT_KERNEL = [
    (0 << 30) | (1 << 20) | (160 << 12) | (1 << 7) | (1 << 1) | 1,
    0x00001000,                       # KERNEL1 data_addr
    0x00002000,                       # KERNEL2 code_addr (16B aligned)
    0, 0, 0,                          # KERNEL3..5 workgroup counts
    (0 << 25) | (2 << 11) | 4,        # KERNEL8 max_instances=128, event_type=2
    (127 << 20),                      # KERNEL9 128x1x1
]
# Indirect dispatch drops KERNEL3..5 for KERNEL6/7 (indirect arg buffer), so 7 dwords.
INDIRECT_KERNEL = [
    DIRECT_KERNEL[0] | (1 << 29),
    DIRECT_KERNEL[1],
    DIRECT_KERNEL[2],
    0x00005000,                       # KERNEL6
    0x00006000,                       # KERNEL7 indirect_addr_lo (4B aligned)
    DIRECT_KERNEL[6],
    DIRECT_KERNEL[7],
]
# Primary terminate: block_type=3 + BIT(28) dealloc-fence, sd_type=PDS, usc_common_shared=1.
TERMINATE_KERNEL = [
    (3 << 30) | (1 << 28) | (1 << 27) | (1 << 1),
    0x00003000 | (1 << 2) | (1 << 1),
    0x00003010,
    0, 0, 0,
    (1 << 25),
    0,
]
STREAM_RETURN = 0x80000000


def _validate(words: Any, **kwargs: Any) -> Tuple[Dict[str, str], Dict[str, Any]]:
    diags: List[Any] = []
    checks: Dict[str, Any] = {}
    validate_cdm_stream(words, diags, checks, **kwargs)
    return {d.code: d.severity for d in diags}, checks


class TestCdmStreamFraming(unittest.TestCase):
    def test_terminate_kernel_alone_passes(self) -> None:
        codes, checks = _validate(list(TERMINATE_KERNEL))
        self.assertEqual(codes, {})
        self.assertTrue(checks["cdm_ok"])
        self.assertTrue(checks["cdm_terminated"])
        self.assertFalse(checks["cdm_returned"])
        self.assertEqual((checks["cdm_kernels"], checks["cdm_ext_kernels"]), (1, 1))

    def test_empty_and_unaligned_streams_fail_closed(self) -> None:
        for words, expected in (([], "CDM_EMPTY_STREAM"), (b"\x00\x01\x02", "CDM_UNALIGNED_STREAM")):
            with self.subTest(expected=expected):
                codes, checks = _validate(words)
                self.assertIn(expected, codes)
                self.assertFalse(checks["cdm_ok"])

    def test_stream_link_requires_two_aligned_dwords(self) -> None:
        link = 1 << 30
        truncated, _ = _validate([link])
        self.assertIn("CDM_LINK_TRUNCATED", truncated)

        unaligned, _ = _validate([link, 0x1002] + TERMINATE_KERNEL)
        self.assertIn("CDM_LINK_UNALIGNED", unaligned)

        ok_codes, ok_checks = _validate([link, 0x1000] + TERMINATE_KERNEL)
        self.assertEqual(ok_codes, {})
        self.assertTrue(ok_checks["cdm_ok"])

    def test_kernel_shorter_than_required_dwords_is_reported(self) -> None:
        codes, checks = _validate(DIRECT_KERNEL[:3])
        self.assertIn("CDM_KERNEL_TRUNCATED", codes)
        self.assertIn("CDM_MISSING_TERMINATE", codes)
        self.assertEqual(checks["cdm_kernels"], 0)

    def test_trailing_dwords_after_terminate_only_warn(self) -> None:
        codes, checks = _validate(DIRECT_KERNEL + TERMINATE_KERNEL + [0x1234])
        self.assertEqual(codes, {"CDM_TRAILING_AFTER_TERM": "warning"})
        self.assertTrue(checks["cdm_ok"])


class TestCdmKernelBitfields(unittest.TestCase):
    def _mutate(self, index: int, value: int) -> Dict[str, str]:
        kernel = list(DIRECT_KERNEL)
        kernel[index] |= value
        return _validate(kernel + TERMINATE_KERNEL)[0]

    def test_direct_dispatch_with_terminate_passes(self) -> None:
        codes, checks = _validate(DIRECT_KERNEL + TERMINATE_KERNEL)
        self.assertEqual(codes, {})
        self.assertEqual((checks["cdm_kernels"], checks["cdm_ext_kernels"]), (2, 1))

    def test_reserved_kernel_bits_and_misaligned_code_addr_are_errors(self) -> None:
        for index, value, expected in (
            (1, 1, "CDM_K1_RESERVED_BIT0"),
            (2, 0x4, "CDM_K2_CODE_UNALIGNED"),
            (6, 1 << 13, "CDM_K8_RESERVED"),
            (7, 1 << 30, "CDM_K9_RESERVED"),
        ):
            with self.subTest(expected=expected):
                codes = self._mutate(index, value)
                self.assertEqual(codes.get(expected), "error")

    def test_zero_data_addr_with_nonzero_pds_data_size_warns(self) -> None:
        kernel = list(DIRECT_KERNEL)
        kernel[1] = 0
        codes, checks = _validate(kernel + TERMINATE_KERNEL)
        self.assertEqual(codes, {"CDM_K1_ZERO_DATA_ADDR": "warning"})
        self.assertTrue(checks["cdm_ok"])

    def test_terminate_kernel_without_dealloc_fence_flags_warns(self) -> None:
        terminate = list(TERMINATE_KERNEL)
        terminate[1] = 0x00003000  # sd_type=NONE, usc_common_shared=0
        codes, checks = _validate(DIRECT_KERNEL + terminate)
        self.assertEqual(codes, {"CDM_TERM_KERNEL_DEALLOC_FENCE_FLAGS": "warning"})
        self.assertTrue(checks["cdm_ok"])


class TestCdmIndirectDispatch(unittest.TestCase):
    def test_indirect_kernel_consumes_seven_dwords(self) -> None:
        codes, checks = _validate(INDIRECT_KERNEL + TERMINATE_KERNEL)
        self.assertEqual(codes, {})
        self.assertEqual((checks["cdm_kernels"], checks["cdm_ext_kernels"]), (2, 1))

    def test_misaligned_indirect_arg_address_is_an_error(self) -> None:
        kernel = list(INDIRECT_KERNEL)
        kernel[4] |= 0x2
        codes, _ = _validate(kernel + TERMINATE_KERNEL)
        self.assertEqual(codes.get("CDM_INDIRECT_UNALIGNED"), "error")


class TestCdmSubstreamReturn(unittest.TestCase):
    def test_substream_terminates_on_stream_return(self) -> None:
        codes, checks = _validate(DIRECT_KERNEL + [STREAM_RETURN], is_substream=True)
        self.assertEqual(codes, {})
        self.assertTrue(checks["cdm_returned"])
        self.assertTrue(checks["cdm_terminated"])
        self.assertEqual(checks["cdm_ext_kernels"], 0)

    def test_substream_warns_on_dwords_after_stream_return(self) -> None:
        codes, checks = _validate(DIRECT_KERNEL + [STREAM_RETURN, 0xDEAD], is_substream=True)
        self.assertEqual(codes, {"CDM_TRAILING_AFTER_TERM": "warning"})
        self.assertTrue(checks["cdm_returned"])

    def test_substream_without_stream_return_is_an_error(self) -> None:
        codes, checks = _validate(list(DIRECT_KERNEL), is_substream=True)
        self.assertEqual(codes.get("CDM_MISSING_TERMINATE"), "error")
        self.assertFalse(checks["cdm_returned"])

    def test_require_terminate_false_accepts_open_stream(self) -> None:
        codes, checks = _validate(list(DIRECT_KERNEL), require_terminate=False)
        self.assertEqual(codes, {})
        self.assertTrue(checks["cdm_ok"])
        self.assertFalse(checks["cdm_terminated"])


if __name__ == "__main__":
    unittest.main()
