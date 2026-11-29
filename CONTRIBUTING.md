# Contributing to `freesilicon/freepvr`

We welcome clean-room contributions from GPU compiler, Vulkan/SPIR-V, and Linux DRM/hardware bring-up engineers.

## 1. Strict Clean-Room Policy (Mandatory)

- **Zero proprietary blobs or vendor source:** Never commit `.spv` binaries, firmware images, vendor `.so` dumps, decompiled vendor code, or NDA documentation.
- **Reproducible clean-room provenance:** Hardware bitfield specs and ISA mappings must be backed by clean-room GLSL 4.60 differential probes or offline round-trip proof vectors.
- **Automated gate:** Every PR must pass `./scripts/clean-room-audit.sh` with zero violations.

## 2. 60-Second Offline Verification

Before opening a PR, run the full offline suite on macOS or Linux (Python 3.9+ stdlib only):

```bash
./scripts/clean-room-audit.sh
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s freepvr-twin/tests -v
```

## 3. High-Signal Issues, Bounties & Collaboration

- Look for issues tagged **`[Screener]`** — self-contained Volcanic ISA/probe/validator tasks verifiable completely offline.
- Standout contributors shipping clean PRs are prioritized for **paid hardware bring-up bounties** and core FreeSilicon collaboration. Open a PR with your passing test output.
