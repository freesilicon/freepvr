# Volcanic Black-Box Provenance Proof (`[V-PROBE]` + `[V-HW]`)

All entries below derive exclusively from clean-room black-box Khronos Vulkan
`VK_KHR_pipeline_binary` / `vkGetPipelineCacheData` captures (`[V-PROBE]`) and live
GPU execution readbacks (`[V-HW]`) on CXTP-48-1536 silicon, with zero vendor binary
disassembly (`0` `[V-BIN]` entries).

## Coverage Summary

| Target Table / Guard | Tagged / Total | Primary Evidence |
|---|---:|---|
| `pco_volcanic_sc_table` (`sc0..sc127`) | `128 / 128` | `[V-PROBE:sc_000..sc_127]` + `[V-HW:hw_sc_rom]` |
| `fop_tst_swap` (`0..7`) | `8 / 8` | `[V-PROBE:ftst_0_neq..ftst_7_lt]` + `[V-HW:hw_fop_tst]` |
| `vmap_pck_conv_fmt` | `44 / 44` (`14` `[V-PROBE]` + `[V-HW]`) | `[V-PROBE]` + `[V-HW:hw_pck_conv_fmt]` |
| `ISA` Families Observed | `14` | `AF32, BIT_LUT16, CTRL, CTRL_BP, DMA, DOT8, EMI, FOP, INT, ITR, MOV, PSB_WR, SMP, TAP` |
| Canonical Register Banks | `9` | `CF, IMM, INTERNAL, NONE, SC, SH, SLOT, TEMP, VI` |
| `BIT_LUT16` (`0x38`, no `0x06`) | `1 / 1` | `[V-PROBE:bit_3in_mux]` + `[V-HW:hw_bit_lut16]` |
| `AF32` `FSIN`/`FCOS` abs/neg | `6 / 6` | `[V-PROBE:af32_sin*]` + `[V-HW:hw_af32_trig]` |
| `SMP` int-coord `REPLACE` LOD | `2 / 2` | `[V-PROBE:smp_texelfetch_*]` + `[V-HW:hw_smp_int_lod]` |
| `pvr_volcanic_format_table` & CSB HW | `PASS=True` | `[V-HW:hw_pvr_formats]` |
| `AF32` `FSQRT` | `4` captures, `4096` inputs | [Differential and readback](AF32-SQRT.md) |
